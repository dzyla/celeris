# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The wiki (wiki.py, docs/wiki): every job type has a page or is bookkeeping, every page renders - math drawn (no TeX
left as text), every {{code}} the source of an object that exists, every [[link]] a page, every {{figure}} a committed
file in both themes within its size budget and made by scripts/wiki_figures, every {{refs}} key a verified reference -
and the dashboard links it and serves its figures."""
import os
import re
import sys

import pytest

from celeris import wiki


def _types():
    from celeris.jobs import registry
    from celeris.moviejobs import movie_registry
    return set(registry()) | set(movie_registry())


def test_every_job_type_has_a_page_or_is_bookkeeping():
    t = _types()
    assert not set(wiki.WIKI_FOR) & set(wiki.BOOKKEEPING)
    assert t <= set(wiki.WIKI_FOR) | set(wiki.BOOKKEEPING), sorted(t - set(wiki.WIKI_FOR) - set(wiki.BOOKKEEPING))
    assert set(wiki.WIKI_FOR) <= t and set(wiki.BOOKKEEPING) <= t     # (no stale names)
    missing = sorted({n for n in wiki.WIKI_FOR.values() if n not in wiki.names()})
    assert not missing, f"job pages not written: {missing}"
    assert all(n in wiki.names() for n, _ in wiki.CONCEPTS), [n for n, _ in wiki.CONCEPTS if n not in wiki.names()]


@pytest.mark.parametrize("name", wiki.names())
def test_page_renders(name):
    with open(wiki._path(name), encoding="utf-8") as fh:
        md = fh.read()
    for ref in re.findall(r"^\{\{code\s+([\w.]+)\s*\}\}\s*$", md, re.M):
        wiki.resolve(ref)                                   # raises when the object is not there
    for link in re.findall(r"\[\[([\w-]+)\]\]", md):
        assert link in wiki.names(), f"{name}: [[{link}]] is not a page"
    out = wiki.page(name)
    assert out and 'class="tex"' not in out, f"{name}: math mathtext cannot draw: " + ", ".join(
        re.findall(r'<code class="tex">([^<]+)</code>', out or ""))
    assert re.search(r"^#\s+\S", md, re.M), f"{name}: no title"
    assert 'class="wfig missing"' not in out, f"{name}: a figure is missing"
    assert "(unknown reference" not in out, f"{name}: a {{refs}} key is not in citations.REFS"
    assert not re.search(r"^\{\{(?!code |figure |demo |refs |jobs\}\})", md, re.M), f"{name}: an unknown {{...}} directive"
    if name in wiki.WIKI_FOR.values():                      # job pages: the parts every page has
        for part in ("## The problem", "## The model", "## The algorithm", "## In the code", "## Settings"):
            assert part in md, f"{name}: no '{part}' section"
        assert "{{code " in md, f"{name}: no live code"


def test_dashboard_links_and_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import uimeta, webapp
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))          # (~ on Windows)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    d = uimeta.annotate([dict(type="Reconstruct")])[0]
    assert d.get("wiki") == "/docs/wiki/reconstruct"
    c = TestClient(webapp.create(str(tmp_path / "work")))
    r = c.get("/docs/wiki")
    assert r.status_code == 200 and "Job pages" in r.text
    assert c.get("/docs/wiki/reconstruct").status_code == 200
    assert c.get("/docs/wiki/no-such-page").status_code == 404
    assert c.get("/docs/wiki/..%2Fpyproject").status_code == 404
    r = c.get("/docs/explain/modes3d")                        # an interactive explainer of docs/explain
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert c.get("/docs/explain/no-such").status_code == 404 and c.get("/docs/explain/..%2Fwiki%2Ffsc").status_code == 404


def test_figures_exist_are_used_and_fit_the_budget():
    """Every {{figure}} has its dark and light file, within wiki.FIG_MAX_BYTES each and the page's budget; every file in
    docs/wiki/figures is a figure some page shows; every {{refs}} key is in citations.REFS."""
    from celeris.citations import REFS
    used = set()
    for name in wiki.names():
        with open(wiki._path(name), encoding="utf-8") as fh:
            md = fh.read()
        figs = wiki.figures_of(md)
        assert len(figs) <= wiki.PAGE_MAX_FIGURES, f"{name}: {len(figs)} figures (at most {wiki.PAGE_MAX_FIGURES})"
        assert len({f for f, _ in figs}) == len(figs), f"{name}: a figure shown twice"
        total = 0
        for fig, caption in figs:
            files = wiki.figure_files(fig)
            assert files, f"{name}: figure {fig} has no {fig}.svg / .png and {fig}.light.* in docs/wiki/figures"
            assert caption.strip(), f"{name}: figure {fig} has no caption"
            for f in files:
                b = os.path.getsize(os.path.join(wiki.FIG_DIR, f))
                assert b <= wiki.FIG_MAX_BYTES, f"{f}: {b // 1024} KB, over {wiki.FIG_MAX_BYTES // 1024} KB"
            total += os.path.getsize(os.path.join(wiki.FIG_DIR, files[0]))
            used.update(files)
        assert total <= wiki.PAGE_MAX_FIG_BYTES, f"{name}: figures {total // 1024} KB (at most {wiki.PAGE_MAX_FIG_BYTES // 1024})"
        unknown = [k for k in wiki.refs_of(md) if k not in REFS]
        assert not unknown, f"{name}: {{{{refs}}}} keys not in citations.REFS: {unknown}"
    files = set(os.listdir(wiki.FIG_DIR)) if os.path.isdir(wiki.FIG_DIR) else set()
    odd = sorted(f for f in files if not wiki.FIG_FILE.fullmatch(f))
    assert not odd, f"files in docs/wiki/figures that are no figure: {odd}"
    unused = sorted(files - used)
    assert not unused, f"figure files no page shows: {unused}"


def test_every_figure_has_its_generator(monkeypatch):
    """Every figure in docs/wiki/figures is registered in scripts/wiki_figures (it regenerates with one command), and
    every registered figure is committed and shown on the pages it names."""
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "wiki_figures")
    if not os.path.isdir(here):
        pytest.skip("no scripts/wiki_figures next to the package")
    # the figure scripts default CELERIS_DEVICE to the CPU on import: set here, so it is put back after this test
    monkeypatch.setenv("CELERIS_DEVICE", os.environ.get("CELERIS_DEVICE", "cpu"))
    sys.path.insert(0, here)
    try:
        import make
        figs = make.load()
    finally:
        sys.path.remove(here)
    committed = {wiki.FIG_FILE.fullmatch(f).group(1) for f in os.listdir(wiki.FIG_DIR) if wiki.FIG_FILE.fullmatch(f)} \
        if os.path.isdir(wiki.FIG_DIR) else set()
    assert committed == set(figs), (sorted(committed - set(figs)), sorted(set(figs) - committed))
    for n, f in figs.items():
        assert f.pages, f"{n}: no page named"
        for page in f.pages:
            with open(wiki._path(page), encoding="utf-8") as fh:
                assert n in {x for x, _ in wiki.figures_of(fh.read())}, f"{n}: not shown on {page}"


def test_style_file_is_not_a_page():
    assert "STYLE" not in wiki.names() and wiki.page("STYLE") is None
    assert os.path.isfile(os.path.join(wiki.WIKI_DIR, "STYLE.md"))


def test_figure_directive_and_route(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import webapp
    html = wiki._render('{{figure no-such-figure "A caption with $x^2$ and [[fsc]]."}}')
    assert "Figure 1." in html and "not found" in html and "<svg" in html and "/docs/wiki/fsc" in html
    assert wiki.figure_path("../wiki/index.md") is None and wiki.figure_path("index.md") is None
    assert wiki.figure_path("x/y.svg") is None and wiki.figure_path(".hidden.svg") is None
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))          # (~ on Windows)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    c = TestClient(webapp.create(str(tmp_path / "work")))
    figs = sorted(os.listdir(wiki.FIG_DIR)) if os.path.isdir(wiki.FIG_DIR) else []
    if figs:
        r = c.get(f"/docs/wiki/figures/{figs[0]}")
        assert r.status_code == 200 and r.headers.get("x-content-type-options") == "nosniff"
    for bad in ("..%2Findex.md", "index.md", "no-such.svg", "..%2F..%2Fpyproject.toml"):
        assert c.get(f"/docs/wiki/figures/{bad}").status_code == 404, bad
    assert c.get("/docs/wiki/STYLE").status_code == 404


def test_math_has_no_background_after_plotstyle():
    """plotstyle sets matplotlib's savefig.facecolor to its dark surface; wiki math must stay transparent anyway (the
    dashboard imports plotstyle, and a formula drawn on a dark box is unreadable in the light theme)."""
    from celeris import plotstyle
    plotstyle.apply("dark")
    wiki.tex_svg.cache_clear()
    svg = wiki.tex_svg(r"\sqrt{2F/(1+F)}")
    fills = set(re.findall(r"fill:\s*(#[0-9a-fA-F]{6})", svg)) | set(re.findall(r'fill="(#[0-9a-fA-F]{6})"', svg))
    assert not fills, fills


def test_links_take_only_safe_schemes():
    """Links in pages and captions: http(s), paths and anchors only (mdpage.safe_url); a javascript: link is text."""
    from celeris import mdpage
    for bad in ("javascript:alert(1)", "JavaScript:alert(1)", "data:text/html,x", "vbscript:x", "//evil.example/x"):
        out = mdpage.to_html(f"[click]({bad})")
        assert "href" not in out and "click" in out, (bad, out)
    cap = wiki._render('{{figure no-such-figure "[click](javascript:alert(1))"}}')
    assert 'href="javascript' not in cap.lower()
    for good, href in (("https://doi.org/10.1/x", "https://doi.org/10.1/x"), ("#the-model", "#the-model"),
                       ("guide-spa.md#pick-particles", "/docs/guide-spa#pick-particles"), ("/docs/wiki/fsc", "/docs/wiki/fsc")):
        assert f'href="{href}"' in mdpage.to_html(f"[x]({good})"), good


def test_figure_path_refuses_symbolic_links(tmp_path, monkeypatch):
    """A figure is a plain file directly in a root's wiki/figures: a linked file, a linked figures folder and a linked
    wiki folder are refused, even when they point at a real figure (nothing outside the documents is served)."""
    from celeris import mdpage
    docs, out = tmp_path / "docs", tmp_path / "private"
    (docs / "wiki" / "figures").mkdir(parents=True)
    out.mkdir()
    (out / "notes.svg").write_text("<svg>private</svg>", encoding="utf-8")
    (out / "notes.txt").write_text("not a figure", encoding="utf-8")
    (docs / "wiki" / "figures" / "real.svg").write_text("<svg/>", encoding="utf-8")
    try:
        os.symlink(out / "notes.txt", docs / "wiki" / "figures" / "x.svg")
        os.symlink(docs / "wiki" / "figures" / "real.svg", docs / "wiki" / "figures" / "y.svg")
        (tmp_path / "docs2" / "wiki").mkdir(parents=True)
        os.symlink(out, tmp_path / "docs2" / "wiki" / "figures")             # a linked figures folder
        (tmp_path / "docs3").mkdir()
        os.symlink(docs / "wiki", tmp_path / "docs3" / "wiki")               # a linked wiki folder
    except (OSError, NotImplementedError):
        pytest.skip("no symbolic links here")
    monkeypatch.setattr(mdpage, "DOC_ROOTS", (str(docs),))
    assert wiki.figure_path("x.svg") is None and wiki.figure_path("y.svg") is None
    assert wiki.figure_path("real.svg") == os.path.realpath(docs / "wiki" / "figures" / "real.svg")
    assert wiki.figure_path("notes.txt") is None
    for other in ("docs2", "docs3"):
        monkeypatch.setattr(mdpage, "DOC_ROOTS", (str(tmp_path / other),))
        assert wiki.figure_path("notes.svg") is None and wiki.figure_path("real.svg") is None, other


def test_pages_and_guides_file_by_file_and_no_links(tmp_path, monkeypatch):
    """One rule for guides, wiki pages and figures (mdpage.doc_file): each file from the repository's docs/ if it has
    it, else from the package's _docs - a partial docs/ neither 404s a page nor mixes versions of one; a page that is a
    symbolic link (to a note outside the documents) is refused, not looked up in the other root."""
    from celeris import mdpage
    repo, pkg, out = tmp_path / "docs", tmp_path / "_docs", tmp_path / "private"
    for d in (repo / "wiki", pkg / "wiki", out):
        d.mkdir(parents=True)
    (repo / "guide-spa.md").write_text("# SPA from the checkout\n", encoding="utf-8")
    (pkg / "guide-spa.md").write_text("# SPA from the wheel\n", encoding="utf-8")
    (pkg / "guide-negative-stain.md").write_text("# Stain from the wheel\n", encoding="utf-8")   # missing in the partial docs/
    (repo / "wiki" / "fsc.md").write_text("# FSC from the checkout\n", encoding="utf-8")
    (pkg / "wiki" / "fsc.md").write_text("# FSC from the wheel\n", encoding="utf-8")
    (pkg / "wiki" / "reconstruct.md").write_text("# Reconstruct from the wheel\n", encoding="utf-8")
    (out / "note.md").write_text("# a private note\n", encoding="utf-8")
    (pkg / "guide-sta.md").write_text("# STA from the wheel\n", encoding="utf-8")
    try:
        os.symlink(out / "note.md", repo / "guide-sta.md")
        os.symlink(out / "note.md", repo / "wiki" / "classes.md")
    except (OSError, NotImplementedError):
        pytest.skip("no symbolic links here")
    monkeypatch.setattr(mdpage, "DOC_ROOTS", (str(repo), str(pkg)))
    read = lambda p: open(p, encoding="utf-8").read()                       # noqa: E731
    assert "checkout" in read(mdpage.docs_path("guide-spa")) and "wheel" in read(mdpage.docs_path("guide-negative-stain"))
    assert mdpage.docs_path("guide-sta") is None and mdpage.docs_path("no-such-guide") is None
    assert "checkout" in read(wiki._path("fsc")) and "wheel" in read(wiki._path("reconstruct"))
    assert wiki._path("classes") == "" and wiki.page("classes") is None
    assert {"fsc", "reconstruct"} <= set(wiki.names()) and "classes" not in wiki.names()
    for bad in ("../pyproject.toml", "wiki/../guide-spa.md", "/etc/passwd", "wiki//fsc.md", ""):
        assert mdpage.doc_file(bad) is None, bad


def test_embedded_code_holds_no_internal_markers():
    """The wiki shows the source of every {{code}} target, comments and docstrings included: none of
    wiki.EMBED_MARKERS (job numbers, review labels, dates, in-house / unpublished data, internal/ paths) may be in it.
    Reword the comment or docstring; never the code."""
    import inspect
    seen, bad = set(), []
    for name in wiki.names():
        with open(wiki._path(name), encoding="utf-8") as fh:
            seen.update(re.findall(r"^\{\{code\s+([\w.]+)\s*\}\}\s*$", fh.read(), re.M))
    for ref in sorted(seen):
        obj = inspect.unwrap(wiki.resolve(ref))
        src, first = inspect.getsourcelines(obj)
        for i, ln in enumerate(src):
            for m in wiki.EMBED_MARKERS:
                hit = re.search(m, ln)
                if hit:
                    bad.append(f"{ref} ({inspect.getsourcefile(obj)}:{first + i}): {hit.group(0)!r}")
    assert not bad, "internal markers in embedded code:\n" + "\n".join(bad)


def test_every_page_opens_in_plain_words():
    """The first section of every page but the index: short, with no math, code or settings."""
    for name in wiki.names():
        if name == "index":
            continue
        with open(wiki._path(name), encoding="utf-8") as fh:
            parts = re.split(r"^## ", fh.read(), flags=re.M)
        assert parts[1].startswith("In plain words\n"), name
        assert not parts[0].split("\n", 1)[1].strip(), f"{name}: text before the opening"
        words = re.split(r"^\{\{", parts[1], flags=re.M)[0]
        assert "$" not in words and "`" not in words, name
        assert 40 < len(words.split()) < 260, f"{name}: {len(words.split())} words"


def test_the_index_leads_to_every_interactive_figure():
    with open(wiki._path("index"), encoding="utf-8") as fh:
        route = fh.read().split("## Learn by trying")[1].split("\n## ")[0]
    for name in wiki.names():
        with open(wiki._path(name), encoding="utf-8") as fh:
            if wiki.demos_of(fh.read()):
                assert f"[[{name}]]" in route, name


def test_class2d_page_shows_the_batch_it_describes():
    """The Class2D page describes the E-step and M-step of one batch by the names in the code (q, z, the two
    torch.matmul calls, ll, hard_pose, numer, dm2) and embeds that function: every name it quotes is in the source
    shown. (Classifier2D._batch became the wrapper that picks a fixed-angle batch's rotations; the steps are in
    _batch_all.)"""
    import inspect
    import re
    from celeris import engine
    md = open(wiki._path("class2d"), encoding="utf-8").read()
    m = re.search(r"The E-step and M-step of one batch\.(.*?)\{\{code celeris\.engine\.Classifier2D\.(\w+)\}\}", md, re.S)
    assert m, "the paragraph and its code block"
    src = inspect.getsource(getattr(engine.Classifier2D, m.group(2)))
    for name in re.findall(r"`([^`]+)`", m.group(1)):
        for word in re.findall(r"[A-Za-z_][A-Za-z_0-9.]*", name.split("=")[0]):
            assert word in src, f"{word!r} (quoted as `{name}`) is not in Classifier2D.{m.group(2)}"
    assert "Ey[" in src and "$y$ shift" in m.group(1)       # z = q x the y shift phases (the products' order)
    # the algorithm section's order of the two products: over k_y first (z holds Ey), then over k_x (ExT)
    assert re.search(r"sum over \$k_y\$ is done for all \$t_y\$ in\s+the first product", md), "the products' order"
    # the likelihood page's batch function: the same rule
    md = open(wiki._path("likelihood"), encoding="utf-8").read()
    m = re.search(r"The full batch function shows(.*?)\{\{code celeris\.engine\.Classifier2D\.(\w+)\}\}", md, re.S)
    assert m, "the likelihood page's paragraph and its code block"
    src = inspect.getsource(getattr(engine.Classifier2D, m.group(2)))
    for name in re.findall(r"`([^`]+)`", m.group(1)):
        assert name in src, f"`{name}` is not in Classifier2D.{m.group(2)}"
