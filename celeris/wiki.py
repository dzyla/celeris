# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The wiki: how cryo-EM processing works behind the dashboard, one page per computational job type plus concept pages
(docs/wiki/*.md), at /docs/wiki/<name>. An educational tool: each job page says what problem the job solves, the idea
in simple terms, the model and the math, a worked example with a figure, the algorithm step by step, the code that
does it, what its settings change and how to read its results. docs/wiki/STYLE.md is the page standard (not served).

Page syntax = the guides' Markdown subset (mdpage.to_html) plus
    $...$ / $$...$$        TeX math (matplotlib mathtext: no network, no JS), drawn as SVG in the text colour; display
                           math on its own lines. mathtext has no environments (aligned, cases): one equation a block
    {{code celeris.mod.fn}} the live source of that function / class / method of the installed package (inspect), in a
                           fold-out block with a link to the file - the code shown is always the code that runs
    {{figure name "caption"}} on its own line: docs/wiki/figures/<name>.svg (or .png / .webp / .jpg) with its
                           light-theme twin <name>.light.svg, numbered "Figure N." in page order; the caption may hold
                           inline $math$, `code`, **bold** and [[links]], no double quotes. Figures are made by
                           scripts/wiki_figures (one command, fixed seeds, synthetic or public data only)
    {{demo name "caption"}} on its own line: an interactive figure (DEMOS; web/wikidemo.js draws it in the browser from
                           web/wikimodel.js, no network), the caption as a figure's. GitHub's wiki shows no scripts:
                           scripts/export_github_wiki.py leaves the caption and a note there
    ## In plain words      the page's first section, without symbols: shown set apart (a box)
    {{refs key1 key2 ...}}  on its own line: a numbered reference list from citations.REFS (verified entries only)
    [[name]]               a link to another wiki page (name = its file name without .md)

Job pages: WIKI_FOR maps every computational job type to its page; BOOKKEEPING lists the types that compute nothing
to explain (imports, exports, selections); tests/test_wiki.py checks every job type is one or the other, every page
renders, every {{code}} resolves, every [[link]] exists, every figure exists in both themes within its size budget,
every figure file is used and every {{refs}} key is in citations.REFS."""
from __future__ import annotations

import functools
import hashlib
import html
import importlib
import inspect
import io
import os
import re

from .mdpage import DOC_ROOTS, doc_file

# Pages and figures are served file by file through mdpage.doc_file (the repository's docs/ first, then the package's
# _docs; no symbolic links). WIKI_DIR / FIG_DIR name the first root that has a wiki, for the checks and figure tools.
WIKI_DIR = os.path.join(DOC_ROOTS[0], "wiki")
if not os.path.isdir(WIKI_DIR):     # an installed wheel: its copy of docs/ (scripts/build_dist.py puts it in _docs)
    WIKI_DIR = os.path.join(DOC_ROOTS[1], "wiki")
REPO = "https://github.com/dzyla/celeris/blob/main/"
FIG_DIR = os.path.join(WIKI_DIR, "figures")
FIG_EXTS = ("svg", "png", "webp", "jpg")
FIG_FILE = re.compile(r"([a-z0-9][a-z0-9-]*)(\.light)?\.(svg|png|webp|jpg)")   # a served figure file's name
FIG_MAX_BYTES = 120 * 1024      # one figure file (one theme); SVG where it is lighter
PAGE_MAX_FIGURES = 4            # figures on one page
PAGE_MAX_FIG_BYTES = 360 * 1024  # all of one page's figures in one theme
NOT_PAGES = ("STYLE",)          # files of docs/wiki that are not served pages (our page standard)
# What the source of a {{code}} target (docstrings and comments included: the wiki shows them) must not hold: job
# numbers, review labels, internal events' dates, internal data or files (tests/test_wiki.py). Comments and docstrings
# of an embedded function may be reworded to pass; its code never changes for the wiki.
EMBED_MARKERS = (
    r"\b[Jj]ob \d{2,3}\b",                              # job 019
    r"\breview (?:[A-Z]+-)?[A-Z]*\d+\b",                 # a review label with its number or date
    r"\breview [A-Z]-[A-Z]+\b",                          # review X-ABCD
    r"(?i)\bin-house\b",
    r"\binternal/",
    r"\b20\d\d-[01]\d(?:-[0-3]\d)?\b",                  # a month or a day (YYYY-MM, YYYY-MM-DD)
    r"(?i)\bunpublished\b",
    r"(?i)\blab(?:oratory)? (?:data )?sets?\b",          # a lab set
)
_FIGURE = re.compile(r'^\{\{figure\s+([a-z0-9][a-z0-9-]*)\s+"([^"]*)"\s*\}\}[ \t]*$', re.M)
_DEMO = re.compile(r'^\{\{demo\s+([a-z0-9][a-z0-9-]*)\s+"([^"]*)"\s*\}\}[ \t]*$', re.M)
# the interactive figures web/wikidemo.js has (its `demos`; tests/test_wiki_demo.py)
DEMOS = ("ctf", "phase-contrast", "averaging", "projection", "class2d", "reconstruct", "fsc", "phase-randomisation", "fourier", "motion", "pick", "bias", "sharpen",
         "helix", "wedge", "slices", "refine", "abinitio", "classes3d", "localreg", "model", "symmetry", "moving", "modes", "sides", "piles", "sorting")
_REFS = re.compile(r"^\{\{refs((?:\s+[a-z0-9_]+)+)\s*\}\}[ \t]*$", re.M)

# job types whose work is bookkeeping (files, catalog rows, choices): no wiki page of their own
BOOKKEEPING = ("Import", "Select", "Starred", "ExportParticles", "ExportPicks", "ImportMap", "ImportMicrographs",
               "ImportParticles", "DownloadEMPIAR", "DownloadCZPortal", "TomoExportWarp", "ParticleSets", "ReviewPicks", "MergePicks", "RefineChain", "TomoImport")

# concept pages, in reading order (the index lists them first)
CONCEPTS = (("overview", "From movies to a map"), ("fourier", "Fourier transforms, sampling and filters"),
            ("ctf", "The contrast transfer function"), ("phase-contrast", "Phase contrast and phase plates"),
            ("projection", "Projections and the central slice"),
            ("likelihood", "Maximum likelihood and expectation-maximisation"),
            ("fsc", "Resolution: the Fourier shell correlation"), ("symmetry", "Symmetry and the asymmetric unit"),
            ("masks-sharpening", "Masks, B-factors and sharpening"),
            ("localreg", "Local regularisation of refinement references"),
            ("map-to-model", "From a map to a protein model"))

# job type -> its page (file name without .md); pages may be shared by related types
WIKI_FOR = {
    "MotionCtf": "motionctf", "RefitCtf": "motionctf", "Curate": "curate", "Denoise": "denoise", "BestMicrographs": "bestmicrographs", "MicrographSubset": "micrographsubset", "Pick": "pick",
    "ManualPick": "pick", "ImportPicks": "importpicks", "DeepPick": "deeppick", "TemplateMatch": "templatematch", "FilamentPick": "filaments",
    "FilamentNet": "filaments", "Extract": "extract", "Class2D": "class2d", "ClassAverages": "classaverages",
    "InitialModel": "initialmodel", "Refine3D": "refine3d", "Reconstruct": "reconstruct", "LocalRefine": "localrefine",
    "HeteroRefine": "class3d", "Class3D": "class3d", "MultiBody": "multibody", "Subtract": "subtract",
    "SymExpand": "symexpand", "SubParticles": "subparticles", "CtfRefine": "ctfrefine", "Polish": "polish", "Sharpen": "sharpen",
    "DensityModify": "densitymodify", "MaskCreate": "maskcreate", "MapScore": "mapscore", "Sieve": "sieve",
    "RebalanceViews": "rebalanceviews", "ParticleCurve": "particlecurve", "AttributeGains": "attributegains", "Modes3D": "modes3d", "ModeMaps": "modes3d",
    "ModelMorph": "modelmorph", "StatePathway": "statepathway", "HelicalSymmetry": "helicalsymmetry",
    "HelicalSearch": "helicalsearch",
    "HelicalIndex": "helicalindex", "HelicalScan": "helicalscan", "AmyloidInitialModel": "amyloidinitialmodel",
    "VolumeTools": "volumetools", "ModelValidate": "modelvalidate", "ModelMap": "modelmap", "Projections": "projections", "SimulateParticles": "simulateparticles", "SymmetryHint": "symmetryhint", "FitModel": "fitmodel", "ModelFromSequence": "modelfromsequence", "Structor": "structor", "Interfaces": "interfaces", "LigandReport": "ligandreport", "LigandRestraints": "ligandrestraints", "UnexplainedDensity": "unexplained",
    "RefineModel": "refinemodel", "TomoMotionCtf": "tomo-preprocess", "TomoAlign": "tomoalign",
    "TomoReconstruct": "tomoreconstruct", "TomoPick": "tomopick", "TomoHandPick": "tomohandpick",
    "TomoExtract": "tomoextract",
    "TomoReconstructParticle": "tomorefine", "TomoRefine3D": "tomorefine", "TomoCtfRefine": "tomoctfrefine",
    "TomoPolish": "tomoctfrefine", "TomoClass3D": "tomoclass3d", "MembraneSegment": "membranesegment",
    "TomoDewedge": "tomodewedge", "PlaceMolecules": "placemolecules", "TomoImportDynamo": "tomoimportdynamo",
    "TomoCropSubvolumes": "tomocropsubvolumes", "SubtomoRefine": "subtomorefine", "TomoExportDynamo": "tomoexportdynamo",
}


def link_for(job_type: str) -> str | None:
    """The job type's wiki page link (/docs/wiki/<page>), or None (bookkeeping, or no page yet)."""
    name = WIKI_FOR.get(job_type)
    return f"/docs/wiki/{name}" if name and os.path.isfile(_path(name)) else None


def _path(name: str) -> str:
    """The file of page `name` (mdpage.doc_file's rule), or "" when there is none (os.path.isfile("") is False)."""
    return doc_file(f"wiki/{name}.md") or ""


def names() -> list[str]:
    """Every page of the wiki (file names without .md), from every root of the documents."""
    found = set()
    for root in DOC_ROOTS:
        d = os.path.join(root, "wiki")
        if os.path.isdir(d):
            found.update(f[:-3] for f in os.listdir(d) if f.endswith(".md") and f[:-3] not in NOT_PAGES)
    return sorted(n for n in found if re.fullmatch(r"[\w-]+", n) and _path(n))


# ------------------------------------------------------------------------------------------------------- math
@functools.lru_cache(maxsize=4096)
def tex_svg(tex: str, display: bool = False) -> str:
    """TeX math as an inline SVG (matplotlib mathtext), drawn in currentColor so it follows the page's theme. A
    formula mathtext cannot parse is shown as its TeX in <code>."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties
    buf = io.BytesIO()
    try:
        # (a white background, removed below: plotstyle, once imported, sets savefig.facecolor to its dark surface,
        # which drew every formula on a dark box in the light theme)
        with matplotlib.rc_context({"savefig.facecolor": "#ffffff", "savefig.edgecolor": "#ffffff",
                                    "savefig.transparent": False}):
            mathtext.math_to_image(f"${tex}$", buf, prop=FontProperties(size=13 if display else 11.5), dpi=72,
                                   format="svg", color="#123456")
    except Exception:                                  # noqa: BLE001 - shown as TeX, the page still renders
        return f'<code class="tex">{html.escape(tex)}</code>'
    svg = buf.getvalue().decode()
    svg = svg[svg.find("<svg"):]
    svg = re.sub(r"#123456", "currentColor", svg)
    svg = re.sub(r"fill:\s*#ffffff", "fill: none", svg)          # the figure's white background patch
    svg = re.sub(r'fill="#ffffff"', 'fill="none"', svg)
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    k = hashlib.md5(tex.encode()).hexdigest()[:8]     # ids unique per formula (several on one page)
    svg = re.sub(r'id="([^"]+)"', lambda m: f'id="{k}{m.group(1)}"', svg)
    svg = re.sub(r'(xlink:href|href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{k}{m.group(2)}"', svg)
    svg = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{k}{m.group(1)})", svg)
    cls = "math display" if display else "math"
    return f'<span class="{cls}" title="{html.escape(tex)}">{svg}</span>'


# ------------------------------------------------------------------------------------------------------- code
def resolve(ref: str):
    """celeris.mod.fn / celeris.mod.Class.method -> the object (ImportError / AttributeError when it is not there)."""
    parts = ref.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for a in parts[i:]:
            obj = getattr(obj, a)
        return obj
    raise ImportError(ref)


def code_block(ref: str) -> str:
    """The live source of ref in a fold-out block, with its file and first line."""
    obj = resolve(ref)
    obj = inspect.unwrap(obj)
    src = inspect.getsource(obj)
    f = inspect.getsourcefile(obj) or ""
    line = inspect.getsourcelines(obj)[1]
    rel = os.path.relpath(f, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace(os.sep, "/")
    n = src.count("\n")
    return (f'<details class="code"><summary><code>{html.escape(ref)}</code> &middot; {html.escape(rel)}:{line} '
            f'&middot; {n} lines <a href="{REPO}{html.escape(rel)}#L{line}">on GitHub</a></summary>'
            f"<pre><code>{html.escape(src)}</code></pre></details>")


# ------------------------------------------------------------------------------------------------------- figures
def figure_files(name: str) -> tuple[str, str] | None:
    """(dark, light) file names of figure `name` (figure_path finds both; the first extension of FIG_EXTS both exist in), or None."""
    for ext in FIG_EXTS:
        dark, light = f"{name}.{ext}", f"{name}.light.{ext}"
        if figure_path(dark) and figure_path(light):
            return dark, light
    return None


def figure_path(fname: str) -> str | None:
    """The file a /docs/wiki/figures/<fname> request serves: a figure file directly in a root's wiki/figures folder
    (mdpage.doc_file: no other name, no sub-folder, no symbolic link - neither the file nor the folder), else None."""
    if not FIG_FILE.fullmatch(fname or ""):
        return None
    return doc_file(f"wiki/figures/{fname}")


def explain_path(name: str) -> str | None:
    """The file a /docs/explain/<name> request serves: an interactive explainer page, docs/explain/<name>.html
    (mdpage.doc_file: no other folder, no symbolic link), else None."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name or ""):
        return None
    return doc_file(f"explain/{name}.html")


def figures_of(md: str) -> list[tuple[str, str]]:
    """[(name, caption)] of a page's {{figure}} lines, in order."""
    return _FIGURE.findall(md)


def demos_of(md: str) -> list[tuple[str, str]]:
    """[(name, caption)] of a page's {{demo}} lines, in order."""
    return _DEMO.findall(md)


def refs_of(md: str) -> list[str]:
    """The citation keys of a page's {{refs}} lines, in order."""
    return [k for m in _REFS.findall(md) for k in m.split()]


def _caption(text: str) -> str:
    """A caption's inline Markdown: $math$, [[links]], `code`, **bold**, *italics*."""
    from .mdpage import _inline
    held = []

    def hold(s: str) -> str:
        held.append(s)
        return f"\x00{len(held) - 1}\x00"
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)", lambda m: hold(tex_svg(m.group(1), False)), text)
    text = re.sub(r"\[\[([\w-]+)\]\]",
                  lambda m: hold(f'<a href="/docs/wiki/{m.group(1)}">{html.escape(_title(m.group(1)))}</a>'), text)
    return re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], _inline(text))


def figure_block(name: str, caption: str, number: int) -> str:
    """A figure: the dark image by default, the light one where the browser prefers a light page (the page's own
    colours follow prefers-color-scheme, mdpage.PAGE), its number and caption."""
    files = figure_files(name)
    cap = f"<figcaption><b>Figure {number}.</b> {_caption(caption)}</figcaption>"
    if files is None:
        return f'<figure class="wfig missing"><p>(figure {html.escape(name)} not found)</p>{cap}</figure>'
    dark, light = (f"/docs/wiki/figures/{f}" for f in files)
    alt = re.sub(r"[$`*]|\[\[|\]\]", "", caption).strip()
    return (f'<figure class="wfig" id="fig-{html.escape(name)}"><picture>'
            f'<source srcset="{light}" media="(prefers-color-scheme: light)">'
            f'<img src="{dark}" alt="{html.escape(alt)}" loading="lazy"></picture>{cap}</figure>')


def demo_block(name: str, caption: str) -> str:
    """An interactive figure: an empty stage that web/wikidemo.js fills, and its caption."""
    cap = f"<figcaption><b>Interactive figure.</b> {_caption(caption)}</figcaption>"
    if name not in DEMOS:
        return f'<figure class="wfig missing"><p>(interactive figure {html.escape(name)} not found)</p>{cap}</figure>'
    return (f'<figure class="wdemo" id="demo-{name}" data-demo="{name}"><div class="stage"><noscript>This figure needs '
            f'JavaScript.</noscript></div>{cap}</figure>')


def refs_block(keys: list[str]) -> str:
    """A numbered reference list of citations.REFS entries (an unknown key is shown as such; the tests refuse it)."""
    from .citations import REFS
    items = []
    for k in keys:
        r = REFS.get(k)
        if r is None:
            items.append(f"<li>(unknown reference {html.escape(k)})</li>")
            continue
        where = f"<i>{html.escape(r.journal)}</i>" + (f" {html.escape(r.volume)}" if r.volume else "") + \
            (((":" if r.volume else ", ") + html.escape(r.pages)) if r.pages else "")
        link = (f' <a href="{html.escape(r.link)}">{html.escape("doi:" + r.doi if r.doi else r.url)}</a>'
                if r.link else "")
        items.append(f"<li>{html.escape(r.authors)} ({r.year}) {html.escape(r.title.rstrip('.'))}. {where}.{link}</li>")
    return '<ol class="refs">' + "".join(items) + "</ol>"


# ------------------------------------------------------------------------------------------------------- pages
def _render(md: str) -> str:
    """Markdown + math + live code + [[links]] -> HTML body."""
    from .mdpage import to_html
    held = []

    def hold(s: str) -> str:
        held.append(s)
        return f"\x00{len(held) - 1}\x00"

    # code blocks first (their text must not be read as math), then display math, then inline math
    md = re.sub(r"^\{\{code\s+([\w.]+)\s*\}\}[ \t]*$", lambda m: hold(code_block(m.group(1))), md, flags=re.M)
    number = iter(range(1, 1000))                      # figures numbered in page order
    md = _FIGURE.sub(lambda m: hold(figure_block(m.group(1), m.group(2), next(number))), md)
    md = _DEMO.sub(lambda m: hold(demo_block(m.group(1), m.group(2))), md)
    md = _REFS.sub(lambda m: hold(refs_block(m.group(1).split())), md)
    md = re.sub(r"\$\$(.+?)\$\$", lambda m: hold(tex_svg(m.group(1).strip(), True)), md, flags=re.S)
    md = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)", lambda m: hold(tex_svg(m.group(1), False)), md)
    md = re.sub(r"\[\[([\w-]+)\]\]", lambda m: hold(f'<a href="/docs/wiki/{m.group(1)}">{html.escape(_title(m.group(1)))}</a>'), md)
    out = to_html(md)
    # a held block alone in a paragraph is set apart
    out = re.sub(r"<p>(\x00\d+\x00)</p>", r"\1", out)
    out = re.sub(r"(<h2[^>]*>In plain words</h2>.*?)(?=<h2|\x00\d+\x00\s*(?:<|$)|$)", r'<section class="plain">\1</section>', out,
                 count=1, flags=re.S)
    return re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], out)


@functools.lru_cache(maxsize=256)
def _title_cached(name: str, mtime: float) -> str:
    try:
        with open(_path(name), encoding="utf-8") as fh:
            m = re.search(r"^#\s+(.*)$", fh.read(), re.M)
        return m.group(1).strip() if m else name
    except OSError:
        return name


def _title(name: str) -> str:
    try:
        return _title_cached(name, os.path.getmtime(_path(name)))
    except OSError:
        return name


STYLE = """:not(pre) > code { overflow-wrap: anywhere; } .math svg { height: auto; vertical-align: middle; }
.math.display { display: block; text-align: center; margin: 14px 0; overflow-x: auto; }
details.code { margin: 12px 0; border: 1px solid var(--line); border-radius: 8px; background: var(--well); }
details.code summary { cursor: pointer; padding: 8px 12px; font-size: 13px; color: var(--ink3); }
details.code pre { margin: 0; border: 0; border-top: 1px solid var(--line); border-radius: 0 0 8px 8px; max-height: 70vh; }
figure.wfig { margin: 22px 0; } figure.wfig img { display: block; max-width: 100%; height: auto; margin: 0 auto;
  border-radius: 8px; } figure.wfig figcaption { font-size: 13.5px; color: var(--ink3); margin-top: 8px; line-height: 1.5; }
span.math svg { max-width: 100%; }
section.plain { background: var(--well); border-left: 3px solid var(--data); border-radius: 0 10px 10px 0; padding: 4px 20px 8px;
  margin: 20px 0; font-size: 16.5px; line-height: 1.65; } section.plain h2 { margin-top: 12px; border: 0; padding: 0; }
figure.wdemo { margin: 22px 0; border: 1px solid var(--line); border-radius: 10px; padding: 14px; }
figure.wdemo figcaption { font-size: 13.5px; color: var(--ink3); margin-top: 10px; line-height: 1.5; }
.dctl { display: flex; flex-wrap: wrap; gap: 12px 22px; align-items: end; margin-bottom: 14px; font-size: 13.5px; }
.phase-views { display: grid; grid-template-columns: minmax(0, 1fr) 28%; gap: 16px; }
.phase-views .dp canvas { display: block; width: 100%; height: auto; border-radius: 6px; }
.phase-views .dplot { height: clamp(180px, 25vw, 232px); }
.phase-readout { display: flex; gap: 10px; justify-content: space-between; align-items: center;
  margin: 12px 0; padding: 10px 0; border-block: 1px solid var(--line); font-size: 14px; }
.phase-readout .dsay { min-height: 0; margin: 0; font-variant-numeric: tabular-nums; }
#demo-phase-contrast :focus-visible { outline: 2px solid var(--ink); outline-offset: 3px; }
@media (max-width: 620px) { .phase-views { grid-template-columns: minmax(0, 1fr); }
  .phase-views .dp { width: min(100%, 220px); justify-self: center; } .phase-views .dplot { height: 180px; } }
.dslide { display: grid; grid-template-columns: 1fr auto; gap: 2px 10px; flex: 1 1 100%; }
.dslide input { grid-column: 1 / -1; width: 100%; margin: 4px 0; accent-color: var(--data); }
.dslide span, .dseg legend { color: var(--ink3); } .dslide output { font-weight: 600; font-variant-numeric: tabular-nums; }
.dseg { border: 0; margin: 0; padding: 0; } .dseg legend { padding: 0 0 4px; } .dseg label { display: inline-block; cursor: pointer; }
.dseg input { position: absolute; opacity: 0; } .dseg span { display: block; padding: 5px 11px; border: 1px solid var(--line);
  margin-right: -1px; } .dseg label:first-of-type span { border-radius: 7px 0 0 7px; } .dseg label:last-of-type span {
  border-radius: 0 7px 7px 0; margin: 0; } .dseg input:checked + span { background: var(--data); border-color: var(--data);
  color: var(--bg); font-weight: 600; } .dseg input:focus-visible + span { outline: 2px solid var(--ink); outline-offset: 2px; }
.dchk { display: flex; gap: 7px; align-items: center; padding: 5px 0; cursor: pointer; } .dchk input { accent-color: var(--data); }
.dctl.two .dslide { flex: 1 1 40%; } .dbtn { font: inherit; color: var(--ink); background: var(--well); border: 1px solid var(--line);
  border-radius: 7px; padding: 5px 12px; cursor: pointer; } .dbtn:hover { border-color: var(--data); }
.dturn { cursor: grab; touch-action: none; } .dturn:active { cursor: grabbing; } .drow.five { grid-template-columns: repeat(5, 1fr); margin-bottom: 10px; }
.drow { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-items: end; } .dt { font-size: 13px; margin-bottom: 5px; min-height: 1.5em; }
.drow canvas { display: block; width: 100%; aspect-ratio: 1; border-radius: 6px; }
.dkey { display: flex; gap: 18px; font-size: 13px; color: var(--ink3); margin: 14px 0 2px 46px; } .dkey .k::before { content: "";
  display: inline-block; width: 14px; height: 10px; border-radius: 2px; margin-right: 6px; background: #3987e5; }
.dkey .dn::before { background: #e66767; } .dkey .ref::before { height: 0; border-top: 2px dashed var(--ink3); border-radius: 0;
  background: none; vertical-align: middle; } .dkey { flex-wrap: wrap; } .dplot { display: block; width: 100%; height: 190px; touch-action: pan-y; }
.dsay { margin: 8px 0 0; min-height: 3.2em; } .drow.pair { grid-template-columns: 1fr 1fr; }
.drow.four { grid-template-columns: repeat(4, 1fr); } .dplot.low { height: 140px; } .dmix { display: grid; grid-template-columns: 1fr 1fr 3.4fr; gap: 12px; align-items: start; } .dmix canvas:not(.dplot) { display: block; width: 100%; aspect-ratio: 1; border-radius: 6px; }
.dmix .dstep { margin: 0 0 2px; font-weight: 400; font-size: 13px; } .dside { display: grid; grid-template-columns: 3.2fr 1fr; gap: 12px; align-items: end; margin-top: 12px; } .dside canvas:not(.dplot) { display: block; width: 100%; aspect-ratio: 1; } .dkey .k[style]::before { background: var(--k); }
.dplot.tall { height: 300px; } .dkey .dash[style]::before { height: 0; background: none; border-top: 2px dashed var(--k); border-radius: 0; vertical-align: middle; }
.dsr { position: absolute; width: 1px; height: 1px; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
#demo-phase-randomisation .dkey { gap: 6px 18px; margin-left: 0; } #demo-phase-randomisation .dstep { font-weight: 400; font-size: 13px; color: var(--ink3); margin: 12px 0 6px; }
.dstep { font-weight: 600; font-size: 14px; margin: 14px 0 6px; } .dbar { height: 10px; border-radius: 5px; margin-top: 6px; } .dkey .tru::before { background: #1baf7a; }
.dkey .old::before { background: var(--ink3); height: 2px; vertical-align: middle; } .dkey .arr::before { background: #f2b33d; } .dkey .two::before { background: #d95926; }
.dkey .miss::before { height: 0; border-top: 3px dashed #f2b33d; border-radius: 0; background: none; vertical-align: middle; }
.dtabs { gap: 8px; } .dtabs .dbtn[aria-pressed=true] { background: var(--data); border-color: var(--data); color: var(--bg); font-weight: 600; } .dnext { margin-top: 10px; }
.dmeter { margin-top: 7px; font-size: 13px; color: var(--ink3); } .dmeter div { height: 8px; border-radius: 4px; background: var(--line); overflow: hidden; } .dmeter i { display: block; height: 100%; width: 0; }
.dmeter span { display: block; min-height: 1.5em; margin-top: 3px; font-variant-numeric: tabular-nums; } .dpick { font: inherit; color: inherit; background: none; border: 2px solid var(--line); border-radius: 9px; padding: 6px; cursor: pointer;
  text-align: left; min-width: 0; } .dpick:hover { border-color: var(--ink3); } .dpick[aria-pressed=true] { border-color: #f2b33d; } .dpick:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }
.dgame { display: grid; grid-template-columns: 1fr 1.7fr; gap: 18px; align-items: start; } .dgame canvas { display: block; width: 100%; aspect-ratio: 1; border-radius: 6px; } .dwalk .drow + .drow { margin-top: 10px; } .dwalk .drow { align-items: start; }
@media (max-width: 620px) { .dmix { grid-template-columns: 1fr 1fr; } .dmix > :last-child { grid-column: 1 / -1; } .dside { grid-template-columns: 1fr; } .dside .dp { width: 50%; } .drow, .drow.four { grid-template-columns: 1fr 1fr; } .drow.five { grid-template-columns: repeat(3, 1fr); } .dsay { min-height: 4.8em; }
  .dctl.two .dslide { flex-basis: 100%; } .dgame { grid-template-columns: 1fr; } .dgame > .dp { width: 62%; } .dgame .drow { grid-template-columns: repeat(3, 1fr); gap: 8px; } .dgame .dpick { padding: 4px; } .dwalk .drow:not(.four):not(.five):not(.pair) { grid-template-columns: repeat(3, 1fr); gap: 8px; } .dwalk .dpick { padding: 4px; } }
@media (prefers-color-scheme: light) { .dkey .up::before { background: #2a78d6; } .dkey .dn::before { background: #e34948; }
  .dkey .two::before { background: #eb6834; } }
ol.refs li { font-size: 13.5px; margin-bottom: 4px; overflow-wrap: anywhere; }
.wnav { font-size: 13px; color: var(--ink3); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px;
  margin: 12px 0 20px; line-height: 1.9; } .wnav b { color: var(--ink); }"""


def _nav(current: str) -> str:
    """Links to the index and the concept pages (the job pages are listed on the index)."""
    items = [("index", "Wiki home")] + list(CONCEPTS)
    return '<div class="wnav">' + " &middot; ".join(
        f"<b>{html.escape(t)}</b>" if n == current else f'<a href="/docs/wiki/{n}">{html.escape(t)}</a>'
        for n, t in items if n == "index" or os.path.isfile(_path(n))) + "</div>"


def page(name: str) -> str | None:
    """The HTML of wiki page `name`, or None when there is none."""
    from .mdpage import PAGE
    if not re.fullmatch(r"[\w-]+", name or "") or name in NOT_PAGES or not os.path.isfile(_path(name)):
        return None
    with open(_path(name), encoding="utf-8") as fh:
        md = fh.read()
    if name == "index":
        md = md.replace("{{jobs}}", _job_table())
    body = _nav(name) + _render(md)
    out = PAGE.format(title=html.escape(_title(name)), body=body, nav=' &middot; <a href="/docs/wiki/index">Wiki</a>')
    if demos_of(md):
        out = out.replace("</body>", '<script src="/web/wikimodel.js"></script><script src="/web/wikispike.js"></script><script src="/web/wikidemo.js"></script></body>', 1)
    return out.replace("</style>", STYLE + "</style>", 1)


def _job_table() -> str:
    """The index's table of job pages: every computational job type and its page."""
    by: dict = {}
    for t, n in sorted(WIKI_FOR.items()):
        by.setdefault(n, []).append(t)
    rows = ["| Page | Job types |", "|---|---|"]
    for n in sorted(by, key=lambda n: _title(n).lower()):
        if os.path.isfile(_path(n)):
            rows.append(f"| [[{n}]] | {', '.join(by[n])} |")
    return "\n".join(rows)
