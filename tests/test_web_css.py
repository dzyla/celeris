# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every stylesheet the dashboard pages carry (style tags, CSS in template literals, .css files) closes its comments:
an unclosed /* swallowed every later rule of tomoview.js (the tomogram slice views drew at the canvas default size)."""
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "celeris" / "web"


def _sheets(path):
    s = path.read_text(encoding="utf-8")
    if path.suffix == ".css":
        return [s]
    return re.findall(r"<style[^>]*>(.*?)</style>", s, re.S) + re.findall(r"textContent\s*=\s*`(.*?)`", s, re.S)


def test_css_comments_close():
    bad = []
    for p in sorted(WEB.glob("*")):
        if p.suffix not in (".js", ".css", ".html"):
            continue
        for b in _sheets(p):
            depth, i = 0, 0
            while True:
                o = b.find("/*", i)
                if o < 0:
                    break
                c = b.find("*/", o + 2)
                if c < 0:
                    bad.append(f"{p.name}: unclosed comment at ...{b[o:o + 60]!r}")
                    break
                i = c + 2
    assert not bad, bad


def test_end_to_end_notes_span_the_job_details():
    js = (WEB / "e2e.js").read_text(encoding="utf-8")
    css = (WEB / "layout.css").read_text(encoding="utf-8")
    note_classes = re.search(r'<span class="([^"]+)"[^>]*>Note:', js).group(1).split()
    note_rules = []
    for selectors, declarations in re.findall(r"([^{}]+)\{([^{}]+)\}", css):
        if any(selector.strip().removeprefix(".") in note_classes for selector in selectors.split(",")):
            note_rules.append(declarations)
    assert any(re.search(r"grid-column:\s*2\s*/\s*-1", rule) for rule in note_rules)
    assert any("overflow-wrap: anywhere" in rule for rule in note_rules)


def _top_classes(text: str) -> set:
    """Classes given a base rule in a file's CSS (inside <style> or a JS CSS string): a rule whose selector list holds
    a bare `.name` (optionally with plain pseudo-classes: `.psrow`, `.psrow:hover`). Variants and parts of a shared
    component (`.jpage.mrws`, `.q.qdraft`, `.stg .stghead`) extend it on purpose and do not count."""
    import re
    out = set()
    for line in text.splitlines():
        if "{" not in line:
            continue
        head = line.split("{")[0]
        if ";" in head or "=>" in head or "(" in head.replace(":not(", "").replace(":is(", ""):
            continue                     # JS (.map(x => {, .then(() => {) or a rule with :has() / calls: not a base rule
        for sel in head.split(","):
            m = re.fullmatch(r"\s*\.([A-Za-z_][\w-]*)(?::[a-z-]+)*\s*", sel)
            if m:
                out.add(m.group(1))
    return out


def test_no_class_styled_unscoped_in_two_files():
    """Each page script's own CSS is global once injected: a class styled with no ancestor in two files is two
    components fighting over one name (pickstyle.js's `.psrow` grid squeezed the preset menu's `.psrow` rows into a
    74 px column). Scope one of them under its container."""
    import glob
    import os
    web = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")
    seen = {}
    for p in sorted(glob.glob(os.path.join(web, "*.js")) + glob.glob(os.path.join(web, "*.html"))
                    + glob.glob(os.path.join(web, "*.css"))):
        for c in _top_classes(open(p, encoding="utf-8").read()):
            name = os.path.basename(p)
            seen.setdefault(c, set()).add("project.html" if name in ("project.html", "layout.css") else name)
    clashes = {c: sorted(f) for c, f in seen.items() if len(f) > 1}
    assert not clashes, clashes
