# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-job guidance (celeris/jobguide.py: when to run a job type and when not to) is complete and names what exists:
every registered job type has a non-empty use_when and skip_when, every `setting` it names is one of that type's
settings or inputs (or a summary key the code writes), every **bold** phrase is a job type or a built-in preset, the
hidden / experimental types say so, the API docstrings, the New job metadata and MCP carry it, and docs/agent-guide.md
holds the current generated text. CPU only, a second.

    pytest -q tests/test_jobguide.py
"""
import dataclasses
import json
import os
import re

from celeris import jobguide, jobpresets, jobs, jobspec, moviejobs, uimeta

SPECS = {**moviejobs.movie_registry(), **jobs.registry()}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = "\n".join(open(os.path.join(dp, f), encoding="utf-8").read() for dp, _, fs in
                   os.walk(os.path.join(ROOT, "celeris")) for f in fs if f.endswith(".py") and f != "jobguide.py")
PLAIN = {m.get("name", t) for t, m in uimeta.TYPES.items()} | set(SPECS)
PLAIN |= {re.sub(r"\s*\(.*\)$", "", n) for n in PLAIN}
PRESETS = {p["name"] for p in jobpresets.BUILTIN}


def own_names(t):
    sp = SPECS[t]
    return {f.name for f in dataclasses.fields(sp.settings)} | {i.name for i in sp.inputs}


def summary_key(name):
    """A key the code writes or reads as a string (a summary key, a result column)."""
    return re.search(r"""["']""" + re.escape(name) + r"""["']|\b""" + re.escape(name) + r"=", SOURCE) is not None


def test_every_job_type_has_guidance():
    missing = sorted(set(SPECS) - set(jobguide.WHEN))
    assert not missing, f"job types without guidance in jobguide.WHEN: {missing}"
    extra = sorted(set(jobguide.WHEN) - set(SPECS))
    assert not extra, f"guidance for job types that are not registered: {extra}"
    for t, w in jobguide.WHEN.items():
        assert set(w) == set(jobguide.KEYS), t
        for k in ("use_when", "skip_when"):
            assert len(w[k].strip()) > 20, (t, k)
        for k, v in w.items():
            assert v == v.strip() and "  " not in v, (t, k)
            assert not v or v[-1] in ".)?", (t, k, v[-30:])


def test_named_settings_exist():
    """A `snake_case` name in a type's guidance is one of its settings or inputs, or a summary key the code writes."""
    bad = []
    for t, w in jobguide.WHEN.items():
        own = own_names(t)
        for k, v in w.items():
            for n in jobguide.names(v):
                if n not in own and not summary_key(n):
                    bad.append((t, k, n))
    assert not bad, f"names that are neither the type's settings / inputs nor summary keys: {bad}"


def test_bold_names_are_jobs_or_presets():
    bad = []
    for t, w in jobguide.WHEN.items():
        for v in w.values():
            for b in re.findall(r"\*\*([^*]+)\*\*", v):
                if " ".join(b.split()) not in PLAIN | PRESETS:
                    bad.append((t, b))
    assert not bad, f"bold phrases that are neither a job type nor a built-in preset: {bad}"


def test_hidden_and_experimental_types_say_so():
    for t in jobguide.WHEN:
        text = " ".join(jobguide.WHEN[t].values()).lower()
        if t in uimeta.HIDDEN:
            assert "hidden" in text, t
        if uimeta.maturity(t)[0] == "experimental" or "Experimental" in uimeta.TYPES.get(t, {}).get("blurb", ""):
            assert "experimental" in text, t


def test_symmetry_and_class_choices_stay_the_users():
    """No guidance tells an agent to detect a point group or to choose classes for the user."""
    for t, w in jobguide.WHEN.items():
        text = " ".join(w.values())
        assert not re.search(r"\b(detect|guess)\w* (the )?(point[- ]group|symmetry)\b", text, re.I), t
    for t in ("InitialModel", "Refine3D", "HeteroRefine"):
        assert "user" in jobguide.WHEN[t]["before"], t           # SYM_USER
    for t in ("Class2D", "Select"):
        assert "user" in " ".join(jobguide.WHEN[t].values()), t


def test_annotate_api_and_mcp_carry_it():
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    assert d["Refine3D"]["when"]["skip_when"] == jobguide.WHEN["Refine3D"]["skip_when"]
    from celeris import api
    doc = api._doc(SPECS["Polish"])
    assert "Skip when: " + jobguide.WHEN["Polish"]["skip_when"] in doc
    from celeris import mcp_server
    h = json.loads(mcp_server.job_help("Polish"))
    assert h["when"]["use_when"] == jobguide.WHEN["Polish"]["use_when"] and h["name"]
    assert "error" in json.loads(mcp_server.job_help("NoSuchType"))
    assert mcp_server.agent_guide().startswith("# ") and mcp_server._agent_guide().startswith("# ")


def test_agent_guide_holds_the_current_guidance():
    """docs/agent-guide.md's per-job section is jobguide.markdown(): `python -m celeris.jobguide --write` refreshes it."""
    with open(os.path.join(ROOT, "docs", "agent-guide.md"), encoding="utf-8") as f:
        md = f.read()
    assert jobguide.BEGIN in md and jobguide.END in md
    assert jobguide.replace_generated(md) == md, "docs/agent-guide.md is stale: python -m celeris.jobguide --write"
    for t in jobguide.WHEN:
        assert f"(`{t}`)" in md, t


def test_agent_guide_in_pages():
    """MCP agent_guide: the introduction and contents first, then one section at a time, paged by offset."""
    from celeris import mcp_server
    toc = mcp_server.agent_guide()
    assert toc.startswith("# ") and "## Contents" in toc and "- ground-rules:" in toc and len(toc) < 20000
    s = mcp_server.agent_guide(section="ground-rules")
    assert s.startswith("## Ground rules") and "## Three ways" not in s
    part = mcp_server.agent_guide(section="particles", limit=1000)       # a ### part of the per-job guidance
    assert part.startswith("### Particles") and "offset=1000" in part
    nxt = mcp_server.agent_guide(section="particles", offset=1000, limit=1000)
    assert nxt and nxt != part
    assert mcp_server.agent_guide(section="no such section").startswith("No section")


def test_agent_guide_without_docs(monkeypatch):
    """A wheel or copied install has no docs/ beside the package: the tool and the resource say so and give the
    per-job guidance from the package instead of failing."""
    import asyncio
    from celeris import mcp_server, mdpage
    monkeypatch.setattr(mdpage, "docs_path", lambda name: None)
    full = mcp_server._agent_guide()
    assert jobguide.MISSING_GUIDE in full and jobguide.markdown() in full
    assert jobguide.MISSING_GUIDE in mcp_server.agent_guide()                        # the contents page
    assert "(`Polish`)" in mcp_server.agent_guide(section="particle corrections")
    r = asyncio.run(mcp_server.server.read_resource("celeris://docs/agent-guide"))
    assert jobguide.MISSING_GUIDE in r[0].content
