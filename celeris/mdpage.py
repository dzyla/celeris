# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The user guides in docs/ as dashboard pages (/docs/<name>): a small Markdown subset to HTML (headings, paragraphs,
lists, fenced code, tables, inline code, bold, italics, links), themed like the dashboard. Without a docs folder (an
installed package) the page links to the repository's copy."""
from __future__ import annotations

import html
import os
import re

GUIDES = (("guide-tutorial", "Tutorials"), ("guide-spa", "Single particle"), ("guide-negative-stain", "Negative stain"), ("guide-helical", "Helical"),
          ("guide-sta", "Tomography / STA"), ("guide-shared", "Shared jobs & tools"))   # the user guides, in this order
DOCS = ("clusters", "scratch", "gpu-locks", "presets", "workflows", "python-api", "agent-guide", "audit-trail", "multi-user", "studio", "admin-config") + tuple(g for g, _ in GUIDES)
# pages served beside the Markdown documents that are made beforehand, not from Markdown: /docs/<name> -> its title
# (built_page; the job connection matrix and flow graph, celeris/jobconnections.py)
PAGES = {"job-connections": "Job connections"}
AGENT_DOCS = ("agent-guide",)      # instructions for AI agents (tests/test_guides.py checks them)
REPO = "https://github.com/dzyla/celeris/blob/main/docs/"

# job type -> its section of a guide (guide#anchor: a heading's slug); tests/test_guides.py checks every anchor exists.
# HELICAL: the section a helical job of that type opens instead (Refine3D with helical_rise_a > 0, a filament Pick ...)
_SPA, _HX, _STA, _SH = "guide-spa", "guide-helical", "guide-sta", "guide-shared"
GUIDE_FOR = {
    "Import": f"{_SPA}#import-movies", "DownloadEMPIAR": f"{_SH}#download-from-empiar", "MotionCtf": f"{_SPA}#motion-correction-and-ctf",
    "RefitCtf": f"{_SPA}#refit-the-ctf-only",
    "Curate": f"{_SPA}#curate-micrographs", "Denoise": f"{_SPA}#denoise-micrographs-for-the-eye", "Starred": f"{_SH}#starred-micrographs", "MicrographSubset": f"{_SPA}#micrograph-subsets", "Pick": f"{_SPA}#pick-particles", "ManualPick": f"{_SPA}#pick-particles",
    "DeepPick": f"{_SPA}#pick-particles", "ReviewPicks": f"{_SPA}#pick-particles",
    "MergePicks": f"{_SPA}#merge-two-pickers",
    "ImportPicks": f"{_SPA}#import-particle-locations-from-another-program",
    "TemplateMatch": f"{_SPA}#pick-particles", "FilamentPick": f"{_HX}#by-hand-or-learned-filamentpick-filamentnet",
    "FilamentNet": f"{_HX}#by-hand-or-learned-filamentpick-filamentnet", "Extract": f"{_SPA}#extract-binned-for-2d",
    "ImportParticles": f"{_SH}#export-to-relion-and-cryosparc", "Class2D": f"{_SPA}#2d-classification-until-clean",
    "Select": f"{_SPA}#2d-classification-until-clean", "MapScore": f"{_SPA}#score-particles-against-a-map",
    "InitialModel": f"{_SPA}#ab-initio-3d", "Refine3D": f"{_SPA}#3d-refinement", "HeteroRefine": f"{_SPA}#3d-classification",
    "Class3D": f"{_SPA}#3d-classification", "LocalRefine": f"{_SPA}#local-and-focused-refinement",
    "Reconstruct": f"{_SPA}#reconstruct-from-poses", "RebalanceViews": f"{_SPA}#balance-viewing-directions", "ClassAverages": f"{_SPA}#class-averages-from-2d-alignments", "ParticleCurve": f"{_SPA}#particles-vs-resolution", "BestMicrographs": f"{_SPA}#best-micrographs",
    "Sieve": f"{_SPA}#particle-sieve",
    "CtfRefine": f"{_SPA}#ctf-refinement-and-polishing",
    "Polish": f"{_SPA}#ctf-refinement-and-polishing", "RefineChain": f"{_SPA}#ctf-refinement-and-polishing",
    "AttributeGains": f"{_SPA}#gains-by-step",
    "Modes3D": f"{_SPA}#flexibility", "ModeMaps": f"{_SPA}#flexibility", "ModelMorph": f"{_SPA}#model-along-a-motion",
    "StatePathway": f"{_SPA}#landscape-and-pathway",
    "MultiBody": f"{_SPA}#local-and-focused-refinement", "Subtract": f"{_SPA}#local-and-focused-refinement",
    "SymExpand": f"{_SPA}#local-and-focused-refinement",
    "SubParticles": f"{_SPA}#sub-particles-localized-reconstruction", "ImportMap": f"{_SH}#maps-from-elsewhere-and-map-tools",
    "ExportParticles": f"{_SH}#export-to-relion-and-cryosparc", "ExportPicks": f"{_SH}#export-to-relion-and-cryosparc",
    "ImportMicrographs": f"{_SPA}#import-micrographs-instead-of-movies", "ParticleSets": f"{_SH}#join-split-or-filter-particles",
    "MaskCreate": f"{_SH}#masks", "Sharpen": f"{_SH}#sharpening-and-local-resolution",
    "DensityModify": f"{_SH}#density-modification", "HelicalSymmetry": f"{_HX}#find-the-helical-symmetry",
    "HelicalSearch": f"{_HX}#search-the-map", "HelicalIndex": f"{_HX}#index-the-layer-lines",
    "HelicalScan": f"{_HX}#scan-the-class-averages",
    "AmyloidInitialModel": f"{_HX}#amyloids-an-initial-model-from-2d-classes",
    "VolumeTools": f"{_SH}#maps-from-elsewhere-and-map-tools", "ModelValidate": f"{_SH}#validation",
    "FitModel": f"{_SH}#atomic-models-fit-into-a-map", "ModelFromSequence": f"{_SH}#atomic-models-from-sequence", "Structor": f"{_SH}#atomic-models-structor-build-from-the-map", "RefineModel": f"{_SH}#atomic-models-refine-in-a-map", "ModelMap": f"{_SH}#validation",
    "Projections": f"{_SH}#projections-of-a-map",
    "SymmetryHint": f"{_SH}#suggest-a-point-group",
    "SimulateParticles": f"{_SH}#simulated-particles",
    "Interfaces": f"{_SH}#atomic-models-interfaces",
    "LigandReport": f"{_SH}#atomic-models-ligand-reports",
    "LigandRestraints": f"{_SH}#atomic-models-ligand-restraints",
    "UnexplainedDensity": f"{_SH}#atomic-models-unexplained-density",
    "TomoImport": f"{_STA}#import-tilt-series", "TomoMotionCtf": f"{_STA}#motion-correction-and-ctf-of-the-tilts",
    "TomoAlign": f"{_STA}#align-the-tilt-series", "TomoReconstruct": f"{_STA}#reconstruct-tomograms",
    "TomoPick": f"{_STA}#pick-in-tomograms", "TomoHandPick": f"{_STA}#pick-by-hand-in-tomograms",
    "TomoExtract": f"{_STA}#extract-tilt-stacks",
    "TomoReconstructParticle": f"{_STA}#first-map-and-refinement-at-bin-2",
    "TomoRefine3D": f"{_STA}#first-map-and-refinement-at-bin-2", "TomoCtfRefine": f"{_STA}#tilt-fits-and-bin-1",
    "TomoPolish": f"{_STA}#tilt-fits-and-bin-1", "TomoClass3D": f"{_STA}#subtomogram-3d-classification",
    "MembraneSegment": f"{_STA}#segment-membranes",
    "TomoDewedge": f"{_STA}#fill-the-missing-wedge",
    "PlaceMolecules": f"{_STA}#place-molecules",
    "TomoImportDynamo": f"{_STA}#import-from-dynamo",
    "TomoCropSubvolumes": f"{_STA}#crop-subtomograms",
    "SubtomoRefine": f"{_STA}#subtomogram-averaging-3d",
    "TomoExportDynamo": f"{_STA}#export-to-dynamo",
    "TomoExportWarp": f"{_STA}#export-to-warp-and-m",
    "DownloadCZPortal": f"{_STA}#download-from-the-cryoet-data-portal",
}
HELICAL = {"Refine3D": f"{_HX}#helical-refinement-with-pose-refinement", "Pick": f"{_HX}#automatic-tracing-pick",
           "Extract": f"{_HX}#extract-segments", "Class2D": f"{_HX}#2d-classification",
           "CtfRefine": f"{_HX}#high-resolution-re-extract-ctf-refinement-refinement-again",
           "HeteroRefine": f"{_HX}#helical-3d-classification", "Class3D": f"{_HX}#helical-3d-classification"}


def guide_links(job_type: str) -> dict:
    """{"guide": the /docs/... link of the job type's section, "guide_helical": its helical section where it has one}
    (uimeta.annotate adds them to the job types the dashboard reads)."""
    out = {}
    if job_type in GUIDE_FOR:
        out["guide"] = "/docs/" + GUIDE_FOR[job_type]
    if job_type in HELICAL:
        out["guide_helical"] = "/docs/" + HELICAL[job_type]
    return out


_PKG = os.path.dirname(os.path.abspath(__file__))
DOC_ROOTS = (os.path.join(os.path.dirname(_PKG), "docs"),     # beside the package: a checkout, an installer's copy
             os.path.join(_PKG, "_docs"))                     # in it: an installed wheel (scripts/build_dist.py)


def doc_file(rel: str, roots=None) -> str | None:
    """The served document docs/<rel> ('guide-spa.md', 'wiki/fsc.md', 'wiki/figures/x.svg'), file by file: the first
    root of DOC_ROOTS that holds it - the repository's docs/ first, then the package's _docs - so a partial docs/ never
    mixes two versions of one page and never hides a page the other root holds. Only a plain file at that very place
    counts: a symbolic link anywhere below the root (the file, or a folder on the way) is refused, so nothing outside
    the documents is ever served; the documents hold no links. None when no root has it."""
    parts = (rel or "").split("/")
    if any(x in ("", ".", "..") or "\\" in x or "\x00" in x for x in parts):
        return None
    for root in (DOC_ROOTS if roots is None else roots):
        p = os.path.join(root, *parts)
        if not os.path.isfile(p):
            continue
        real = os.path.realpath(p)
        return real if real == os.path.join(os.path.realpath(root), *parts) else None
    return None


def built_page(name: str) -> str:
    """The HTML of one of PAGES."""
    if name == "job-connections":
        from . import jobconnections
        return jobconnections.page()
    raise KeyError(name)


def docs_path(name: str) -> str | None:
    """The file of served document `name` (DOCS), by doc_file's rule, else None."""
    return doc_file(name + ".md") if name in DOCS else None


def _inline(t: str) -> str:
    parts = re.split(r"(`[^`]+`)", t)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(f"<code>{html.escape(p[1:-1])}</code>")
            continue
        p = html.escape(p, quote=False)
        p = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{html.escape(_href(m.group(2)))}">{m.group(1)}</a>'
                   if safe_url(m.group(2)) else m.group(1), p)
        p = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", p)
        p = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<i>\1</i>", p)
        out.append(p)
    return "".join(out)


def safe_url(u: str) -> bool:
    """A link target a page may carry: http(s), a path (relative or from the root) or a #anchor - no other scheme
    (javascript:, data:, ...), no control characters. Other links are shown as their text."""
    if not u or any(ord(c) < 32 or ord(c) == 127 for c in u):
        return False
    if re.match(r"https?://", u, re.I):
        return True
    return not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", u) and not u.startswith("//") and not u.startswith("\\")


def _href(h: str) -> str:
    """A document link as the dashboard serves it. The files link each other by relative paths, so that they also work
    where the files are read directly (the repository on GitHub): guide-spa.md -> /docs/guide-spa, wiki/fsc.md ->
    /docs/wiki/fsc (a guide's link to a wiki page), ../guide-spa.md -> /docs/guide-spa (a wiki page's link to a
    guide). Other links are kept."""
    m = re.fullmatch(r"(?:\.?/)?(?:docs/)?(?:\.\./)?(\w[\w-]*)\.md(#.*)?", h)
    if m and m.group(1) in DOCS:
        return f"/docs/{m.group(1)}{m.group(2) or ''}"
    m = re.fullmatch(r"(?:\.?/)?(?:docs/)?wiki/(\w[\w-]*)\.md(#.*)?", h)
    if m and doc_file(f"wiki/{m.group(1)}.md"):
        return f"/docs/wiki/{m.group(1)}{m.group(2) or ''}"
    return h


def _slug(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", t).lower()).strip("-")


def _list(lines: list, i: int, indent: int) -> tuple[str, int]:
    """A list from line i whose items start at this indent; deeper-indented items are a nested list inside the item
    before them, other indented lines continue it. Returns (html, the next line)."""
    tag, items = None, []                         # items: [text, nested html]
    while i < len(lines):
        m = re.match(r"(\s*)([*-]|\d+\.)\s+(.*)", lines[i])
        if m and len(m.group(1)) > indent and items:
            sub, i = _list(lines, i, len(m.group(1)))
            items[-1][1] += sub
            continue
        if m and len(m.group(1)) == indent:
            kind = "ol" if m.group(2)[0].isdigit() else "ul"
            if tag and kind != tag:               # a list of the other kind starts
                break
            tag = kind
            items.append([m.group(3), ""])
        elif not m and lines[i].startswith(" " * (indent + 2)) and lines[i].strip() and items:
            items[-1][0] += " " + lines[i].strip()
        else:
            break
        i += 1
    return f"<{tag}>" + "".join(f"<li>{_inline(x)}{sub}</li>" for x, sub in items) + f"</{tag}>", i


def to_html(md: str) -> str:
    lines, out, i = md.split("\n"), [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j])) + "</code></pre>")
            i = j + 1
            continue
        if re.fullmatch(r"\s*<!--.*-->\s*", ln):     # an HTML comment line (a generated section's markers): not shown
            i += 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", ln)
        if m:
            n, t = len(m.group(1)), _inline(m.group(2))
            out.append(f'<h{n} id="{_slug(t)}">{t}</h{n}>')
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                    rows.append([_inline(c.replace("\\|", "|")) for c in cells])
                i += 1
            if rows:
                out.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in rows[0]) + "</tr>"
                           + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:])
                           + "</table>")
            continue
        m = re.match(r"(\s*)([*-]|\d+\.)\s+(.*)", ln)
        if m:
            h, i = _list(lines, i, len(m.group(1)))
            out.append(h)
            continue
        if not ln.strip():
            i += 1
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,4}\s|```|\||\s*([*-]|\d+\.)\s)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")
    return "\n".join(out)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,
initial-scale=1"><title>{title} - Celeris</title><link rel="icon" href="/favicon.svg"><style>
:root {{ --bg: #0f1418; --ink: #e5ecef; --ink3: #93a3ab; --line: #26323a; --well: #151d23; --data: #5cc8d8; }}
@media (prefers-color-scheme: light) {{ :root {{ --bg: #fbfcfc; --ink: #1b2328; --ink3: #5b6a72; --line: #d9e1e4;
  --well: #f1f5f6; --data: #0b7d8f; }} }}
body {{ background: var(--bg); color: var(--ink); font: 15px/1.6 system-ui, sans-serif; margin: 0; }}
main {{ max-width: 860px; margin: 0 auto; padding: 24px 16px 80px; }} a {{ color: var(--data); }}
h1 {{ font-size: 26px; }} h2 {{ font-size: 20px; margin-top: 34px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }}
h3 {{ font-size: 16px; margin-top: 24px; }} code {{ background: var(--well); padding: 1px 4px; border-radius: 4px;
  font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }}
pre {{ background: var(--well); border: 1px solid var(--line); border-radius: 8px; padding: 12px; overflow: auto; }}
pre code {{ background: none; padding: 0; }} table {{ border-collapse: collapse; display: block; overflow: auto; }}
td, th {{ border: 1px solid var(--line); padding: 4px 8px; text-align: left; vertical-align: top; font-size: 13.5px; }}
.back {{ font-size: 13px; color: var(--ink3); }}</style></head><body><main>
<p class="back"><a href="/project">&larr; back to the dashboard</a>{nav}</p>
{body}</main></body></html>"""


def page(name: str) -> str | None:
    p = docs_path(name)
    if p is None:
        return None
    with open(p, encoding="utf-8") as f:
        md = f.read()
    m = re.search(r"^#\s+(.*)$", md, re.M)
    nav = "".join(f" &middot; <a href=\"/docs/{g}\">{html.escape(t)}</a>" if g != name else f" &middot; <b>{html.escape(t)}</b>"
                  for g, t in GUIDES) if name.startswith("guide-") else ""
    return PAGE.format(title=html.escape(m.group(1) if m else name), body=to_html(md), nav=nav)
