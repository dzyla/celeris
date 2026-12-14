# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Other programs' names in user-visible text (celeris/web strings, docs, README): the project's documentation rule -
other programs are named for formats, import / export, cited published methods and measured comparisons, never as a
shorthand for a tool of ours ("X-like", "X's triple refine"). The Coot look, mode, colour ("Coot blue"), mouse scheme and
key layout keep Coot's name, cited to Emsley et al. 2010.

Two checks on every mention of Coot, ISOLDE, Phenix, ChimeraX or PyMOL (JS / Python comments stripped; uimeta.py and
jobguide.py are the forms' and guide's help text):
  1. a refused form anywhere: "<name>-like" / "<name>-style", "in the manner of <name>", "<name>'s <tool>" for a tool
     of ours (REFUSED_TOOLS);
  2. otherwise the mention must sit in an allowed context within its sentence (ALLOWED: a citation, a file / format /
     import / export / command, a measured comparison, or the kept Coot viewer names); comparison reports are allowed
     whole (REPORTS).
"""
from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = r"(?:Coot|ISOLDE|Phenix|ChimeraX|PyMOL)"

# measured comparisons from start to end (each row names the program it was measured against)
REPORTS = {"docs/model-refine-benchmark.md", "docs/model-refine-vs-phenix.md", "docs/validation-agreement.md",
           "docs/benchmarks.html", "docs/results.md", "docs/status.md"}

REFUSED_TOOLS = (r"triple refine|regulari[sz]e|jiggle|fill partial|real-space refine|refine zone|make link|"
                 r"environment|Add Alt|Add Terminal|Edit Chi|Rotate|glycan builder|symexp|roving|isomesh|map eraser|"
                 r"move picked|tug|Measures|refinement weight|NCS ghosts|ligand-site|states\b|map-driven")
REFUSED = [re.compile(NAMES + r"[- ](?:like|style)\b"),
           re.compile(r"in the manner of (?:the )?" + NAMES),
           re.compile(NAMES + r"(?:'s|\\'s) (?:" + REFUSED_TOOLS + ")")]

ALLOWED = re.compile(
    # citations
    r"et al\.|\b(?:19|20)\d\d\b|doi|Pettersen|Goddard|Emsley|Croll|Terwilliger|Afonine|"
    # files, formats, import / export, commands
    r"\.cxc|\.cif|mmCIF|\bPDB\b|format|file|script|\bopens?\b|\bread|\bwrit|export|import|Copy for|view matrix|"
    r"defattr|command|hybrid-36|monomer|dictionary|eLBOW|AceDRG|at the origin|shows a map|\bfor (?:ChimeraX|Coot)\b|"
    r"\bin (?:ChimeraX|Coot)\b|fitmap|"
    # measured comparisons
    r"against|compar|benchmark|\bvs\.?\b|\bthan\b|agree|differ|measured|reference program|phenix\.|resolve_cryo_em|"
    r"real_space_refine|molprobity|map_model_cc|map_sharpening|Phenix \d|ChimeraX \d|yardstick|camera|CPU|FSC|"
    r"Q-score|CC_mask|clash|\d\.\d\d|\d,\d\d\d|"
    # the kept Coot viewer names: look, mode, colour, mouse, keys
    r"Coot blue|Coot, by chain|Coot 0\.9\.8|Coot's (?:mouse|mesh|map|front|colours|model colours|keys|conventions)|\(Coot\\?'s\)|"
    r"as Coot|\(Coot\)|Mouse \((?:as )?Coot|>Coot<|'Coot'|\*\*Coot\*\*|\*Coot\*|Coot look|Coot\)|\bCoot:")


def _balanced(prefix: str) -> bool:
    """No string left open in prefix (an even count of each quote character, escapes ignored)."""
    p = re.sub(r"\\.", "", prefix)
    return all(p.count(q) % 2 == 0 for q in "'\"`")


def _strip_comments(text: str, mark: str) -> str:
    """Code without its comments: whole-line comments, and a trailing comment (mark after whitespace) outside strings;
    JS block comments too."""
    if mark == "//":
        text = re.sub(r"(?m)^\s*/\*.*?\*/", " ", text, flags=re.S)
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith(mark):
            continue
        for k in [m.start() for m in re.finditer(r"\s" + re.escape(mark), line)]:
            if _balanced(line[:k]):
                line = line[:k].rstrip()
                break
        out.append(line)
    return "\n".join(out)


def _files():
    for d, exts in (("celeris/web", (".js", ".html")), ("docs", (".md", ".html"))):
        for base, _, names in os.walk(os.path.join(ROOT, d)):
            for n in names:
                if n.endswith(exts):
                    yield os.path.relpath(os.path.join(base, n), ROOT).replace(os.sep, "/")
    yield from ("README.md", "celeris/uimeta.py", "celeris/jobguide.py")      # (the forms' and the guide's help text)


_END = re.compile(r"(?<!\bal)(?<!\be\.g)(?<!\bi\.e)\.\s|\n\s*\n")


def _sentence(text: str, i: int, j: int) -> str:
    """The sentence around text[i:j] (bounded by a full stop other than "et al." / "e.g.", a blank line, or 300
    characters either way)."""
    lo = max(0, i - 300)
    starts = [m.end() for m in _END.finditer(text, lo, i)]
    a = starts[-1] if starts else lo
    m = _END.search(text, j, j + 300)
    return text[a:m.start() if m else j + 300]


def _normal(text: str) -> str:
    """Typographic apostrophes and hyphens as ASCII ones."""
    return text.translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u2010": "-", "\u2011": "-", "\u2013": "-"}))


def mentions():
    """(file, refused?, sentence) of every mention outside a report that is refused or has no allowed context."""
    bad = []
    for rel in _files():
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            continue
        text = _normal(open(path, encoding="utf-8", errors="replace").read())
        if rel.endswith(".js"):
            text = _strip_comments(text, "//")
        elif rel.endswith(".py"):
            text = _strip_comments(text, "#")
        for m in re.finditer(r"\b" + NAMES + r"\b", text):
            lo = max(0, m.start() - 40)
            near = text[lo:m.end() + 60]
            # refused: a refused form that contains this very mention
            if any(lo + r.start() <= m.start() < lo + r.end() for x in REFUSED for r in x.finditer(near)):
                bad.append((rel, True, " ".join(near.split())))
            elif rel not in REPORTS and not ALLOWED.search(_sentence(text, m.start(), m.end())):
                bad.append((rel, False, " ".join(_sentence(text, m.start(), m.end()).split())[:300]))
    return bad


def test_other_programs_named_only_for_formats_citations_and_comparisons():
    bad = mentions()
    assert not bad, "other programs named outside formats, citations and comparisons:\n" + "\n".join(
        f"  {f}: {'refused form' if r else 'no allowed context'}: {s}" for f, r, s in bad)


def test_the_rule_refuses_and_allows():
    """The patterns themselves: the refused forms fail, the kept names and the allowed contexts pass."""
    refused = ["a Coot-like mesh", "ChimeraX-style commands", "three in a row (Coot's triple refine; key t)",
               "the mates (PyMOL's symexp)", "in the manner of the ChimeraX map eraser", "ISOLDE's tugging"]
    for s in refused:
        assert any(r.search(s) for r in REFUSED), s
    allowed = ["Coot blue", "Mouse (as Coot): left-drag turns", "Keys (Coot 0.9.8's)", "open it in ChimeraX or Coot",
               "the Coot look (Emsley et al. 2010)", "Phenix 2.1: 0.533 from the same starts", "a ChimeraX .cxc script"]
    for s in allowed:
        assert not any(r.search(s) for r in REFUSED) and ALLOWED.search(s), s
    assert not ALLOWED.search("the rigid search, as Phenix does it")
    assert _strip_comments("x = 'a // PyMOL'; f()  // PyMOL note", "//") == "x = 'a // PyMOL'; f()"
    assert _normal("Coot\u2019s triple refine") == "Coot's triple refine"
    assert _sentence("One. As in Emsley et al. 2010 the Coot view. Next.", 30, 34).strip() == "As in Emsley et al. 2010 the Coot view"
