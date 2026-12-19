# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The wiki on the project site (scripts/build_site_wiki.py, run by .github/workflows/pages.yml): every page is written,
every address on it is relative to the site or a full URL (none of the dashboard's absolute paths), every file a page
loads is there, the interactive figures' scripts are on their pages, GitHub links name the build's commit, and every
page of the site links to the wiki."""
import glob
import importlib.util
import os
import re

import pytest

from celeris import wiki

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _builder():
    spec = importlib.util.spec_from_file_location("build_site_wiki", os.path.join(ROOT, "scripts", "build_site_wiki.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("site"))
    repo = wiki.REPO
    try:
        done = _builder().build(out, COMMIT)
    finally:
        wiki.REPO = repo                                # (the build points the {{code}} links at its commit)
    return out, done


def test_every_page_is_written(site):
    out, done = site
    assert "index" in done
    assert sorted(done) == sorted(n for n in wiki.names() if wiki.page(n) is not None)
    for n in done:
        assert os.path.isfile(os.path.join(out, "wiki", f"{n}.html"))


def _check(d, n, attr, url):
    assert not url.startswith("/"), f"{n}: {attr}={url}"                  # a dashboard address
    if re.match(r"[a-z]+:", url) or url.startswith("#"):
        return
    path = url.split("#", 1)[0].split("?", 1)[0]
    if path.startswith("../"):                                             # the site's own pages and assets (docs/)
        assert os.path.isfile(os.path.join(ROOT, "docs", path[3:])), f"{n}: {url} missing"
    else:
        assert os.path.isfile(os.path.normpath(os.path.join(d, path))), f"{n}: {url} missing"


def test_addresses_are_the_sites_and_resolve(site):
    out, done = site
    d = os.path.join(out, "wiki")
    demos = 0
    for n in done:
        text = open(os.path.join(d, f"{n}.html"), encoding="utf-8").read()
        for attr, value in re.findall(r'\b(href|src|srcset)="([^"]*)"', text):
            urls = [c.split()[0] for c in value.split(",") if c.strip()] if attr == "srcset" else [value]
            for url in urls:
                _check(d, n, attr, url)

        assert "blob/main/" not in text, n                                 # GitHub links name the commit
        if 'data-demo="' in text:
            demos += text.count('data-demo="')
            for f in ("wikimodel.js", "wikispike.js", "wikidemo.js"):
                assert f'src="js/{f}"' in text, f"{n}: {f}"
    assert demos == sum(len(wiki.demos_of(open(wiki._path(n), encoding="utf-8").read())) for n in done)
    code = open(os.path.join(d, "fsc.html"), encoding="utf-8").read()
    assert f"github.com/dzyla/celeris/blob/{COMMIT}/celeris/" in code


def test_phase_contrast_is_a_live_concept_on_both_sites(site):
    out, done = site
    assert "phase-contrast" in done and "phase-contrast" in dict(wiki.CONCEPTS)
    with open(os.path.join(out, "wiki", "phase-contrast.html"), encoding="utf-8") as f:
        page = f.read()
    for html in (page, wiki.page("phase-contrast")):
        assert 'data-demo="phase-contrast"' in html
        assert "def ambiguous_phase(" in html and "def _search_phase(" in html
    assert 'src="js/wikidemo.js"' in page
    with open(os.path.join(out, "wiki", "index.html"), encoding="utf-8") as f:
        assert 'href="phase-contrast.html"' in f.read()


def test_every_site_page_links_to_the_wiki():
    for page in sorted(glob.glob(os.path.join(ROOT, "docs", "*.html"))):
        nav = re.search(r'<nav class="nav".*?</nav>', open(page, encoding="utf-8").read(), re.S)
        assert nav and '<a href="wiki/index.html">Wiki</a>' in nav.group(0), os.path.basename(page)


def test_github_wiki_demo_notes_link_to_the_site(site):
    """Every interactive figure's note in the GitHub wiki links to a page and an anchor the site build wrote."""
    out, done = site
    spec = importlib.util.spec_from_file_location("export_github_wiki", os.path.join(ROOT, "scripts", "export_github_wiki.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prefix = mod.SITE_WIKI + "/"
    n_links = 0
    for n in done:
        md = mod.convert(n, COMMIT)
        for page, anchor in re.findall(re.escape(prefix) + r"([\w-]+)\.html#([\w-]+)", md):
            text = open(os.path.join(out, "wiki", f"{page}.html"), encoding="utf-8").read()
            assert f'id="{anchor}"' in text, f"{n}: {page}#{anchor}"
            n_links += 1
    assert n_links == sum(len(wiki.demos_of(open(wiki._path(n), encoding="utf-8").read())) for n in done) > 0


def test_relink_maps_queries_srcset_and_dashboard_routes():
    b = _builder()
    figs = set()
    out = b.relink('<a href="/docs/wiki/fsc?x=1#demo-fsc">a</a><img srcset="/docs/wiki/figures/a.svg 1x, '
                   '/docs/wiki/figures/b.svg 2x"><a href="/docs/wiki/">w</a><a href="/project">p</a>'
                   '<a href="https://github.com/dzyla/celeris/blob/main/celeris/wiki.py">c</a>', COMMIT, figs)
    assert 'href="fsc.html#demo-fsc"' in out and 'srcset="figures/a.svg 1x, figures/b.svg 2x"' in out
    assert 'href="index.html"' in out and 'href="../index.html"' in out and figs == {"a.svg", "b.svg"}
    assert f"blob/{COMMIT}/celeris/wiki.py" in out


def test_explainer_links_and_files():
    """An explainer link of a wiki page maps to the site's copy of docs/explain, and the explainer pages exist and are
    served only by name (no other folder)."""
    b = _builder()
    assert b.site_url("/docs/explain/modes3d", "", set()) == "../explain/modes3d.html"
    assert wiki.explain_path("modes3d") and wiki.explain_path("modes3d").endswith(os.path.join("explain", "modes3d.html"))
    for bad in ("../wiki/fsc", "modes3d.html", "", "x/y"):
        assert wiki.explain_path(bad) is None
    for f in glob.glob(os.path.join(os.path.dirname(__file__), "..", "docs", "explain", "*.html")):
        text = open(f, encoding="utf-8").read()
        assert not re.search(r'<script[^>]+src=|<link[^>]+href="https?:', text), f   # self-contained: no outside requests
