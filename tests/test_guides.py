# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The user guides (docs/guide-*.md, served by the dashboard at /docs/<name>) are tied to the code: every setting name
written in `code style` is a setting of some job type, every preset named in bold is a built-in preset of today, every
job type has a guide section whose anchor exists, and every served page renders. A renamed setting or preset fails
here, not in front of a user. CPU only, a second.

    pytest -q tests/test_guides.py
"""
import dataclasses
import os
import re

import pytest

from celeris import jobpresets, jobs, jobworkflows, jobspec, mdpage, moviejobs, uimeta

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
SPECS = {**moviejobs.movie_registry(), **jobs.registry()}
GUIDES = [g for g, _ in mdpage.GUIDES]
SETTINGS = {f.name for sp in SPECS.values() for f in dataclasses.fields(sp.settings)}
INPUTS = {i.name for sp in SPECS.values() for i in sp.inputs}
PRESETS = {p["name"] for p in jobpresets.BUILTIN}
PRESETS |= {w["name"] for w in jobworkflows.BUILTIN}               # built-in workflows
PLAIN = {m.get("name", t) for t, m in uimeta.TYPES.items()} | set(SPECS)
PLAIN |= {re.sub(r"\s*\(.*\)$", "", n) for n in PLAIN}      # "CTF refinement" for "CTF refinement (per-particle defocus)"
LABELS = {e.get("label", "") for m in uimeta.TYPES.values() for e in m.get("fields", {}).values()}   # form labels
LABELS |= {re.sub(r"\s*\(.*\)$", "", x) for x in LABELS}          # without their unit
LABELS |= {s["name"] for m in uimeta.TYPES.values() for s in m.get("sections", ())}             # form sections
LABELS |= {s.get("switch", "") for m in uimeta.TYPES.values() for s in m.get("sections", ())}   # their switches
PRESETS |= {jobpresets.DEFAULT}                                       # the Default card of every preset row

# `code` words that are not settings: summary keys, Python / MCP names, files, environment variables
NOT_SETTINGS = {"psi_prior_deg", "live_rule_res_a", "half_cc_20_60", "import_movies", "motion_ctf", "initial_model", "ctf_refine",
                "tomo_import", "tomo_motion_ctf", "tomo_align", "tomo_reconstruct", "tomo_pick", "tomo_extract",
                "tomo_refine3d", "tomo_ctf_refine", "tomo_polish", "helical_search", "new_job", "job_presets",
                "job_types", "export_job", "save_preset", "tilt_series", "cc_other_hand", "fetch_emdb",
                "flip_hand", "the in-house D2 set", "jobs_per_gpu", "gpu_busy_ok", "rebuild_job",
                "empiar_entry", "download_empiar", "save_workflow", "apply_workflow", "junk_box", "junk_dist_a",
                "search_limits", "update_auto", "update_requests", "chain_support", "issue_report",
                "particle_format", "live_collection_finished"}
# bold words that are neither a preset nor a job type: buttons, menu items, stages, emphasis
BOLD_OK = {"Display", "Tools", "Panel", "Touchpad", "Focus", "Exit focus", "Finish review", "Details", "Reopen to change the picks", "Zone", "Surface", "Focus on click", "Model in the map", "Model", "Density", "Cross view", "Go to", "To check", "Preview ticked", "Fit ticked…", "From .mdoc files", "From RELION 5", "From tilt stacks", "Save selection", "Compare", "Project → Publication report",
           "☆ Mark final (for the report)", "Project → Compute & storage", "Live", "Micrograph gate", "Particle filter", "2D classes",
           "Ab initio", "Refine", "Particles", "Reference map", "Use in refinement", "Other hand (…°)",
           "The automatic Select (mode auto) does not work on negative stain", "not", "Score landscape", "Candidates",
           "Map", "+ Map", "Maps", "+ Sharpened", "+ Blurred", "Mesh sampling", "Browse…", "Upload…", "Statistics", "Tilt series", "Tomogram", "Picks / particles", "Particle images", "FSC", "Directional FSC", "Single particle", "Negative stain", "Helical", "Tomography",
           "spheres", "template", "blob", "star", "annotations", "learned", "filament", "filament_net", "membrane", "pretrained", "hand from the CTF", "Select particles by their values",
           "Select classes", "Extract", "Particle subtraction", "Pick", "Map tools", "Pick filaments by hand",
           "New job", "Preset", "Save as preset…", "Undo preset", "directional FSC", "Helical symmetry", "References", "End to end",
           "Edit", "Sphere", "Radius", "Refine zone", "Map weight", "Accept", "Reject", "Undo", "Redo", "Tug", "Anneal", "Save…",
           "Problems", "Mouse and keys", "New", "Fixed", "Tools", "Chain", "Regularize", "Rigid body", "Swing", "Auto-fit", "Pepflip", "Backrub", "Rebuild",
           "All", "Build", "Mutate", "Add residue", "Cis ↔ trans", "Residue", "Side chain", "Add sugar", "Next sugar", "Glycan tree", "Build tree", "Walk tree", "Parent", "Child", "Branch", "Find", "Add", "At centre", "Disulfide", "Form", "Break",
           "Numbers", "Versions", "Save version…", "Restore", "Around the centre", "Crosshair", "Environment", "Restraints", "NCS", "Measure",
           "Apply to NCS copies", "Pick two atoms", "Reference", "Helix / strand", "Look", "Bright", "Coot", "Classic",
           "Context", "Faint", "Grey sticks", "Normal", "Off", "Sticks within",
           "Audit trail…", "Audit trail", "Add FASTA…", "Find structures", "Colour by confidence", "Fragments", "Unexplained",
           "Project → People", "Add user", "Range",
           "Report issue", "Copy report", "Open issue on GitHub",   # the Refine model page's Edit tab (web/modeledit.js)
           "One job per class", "Join into one job", "Refine each class…",
           "Build model (Structor)…", "Structor (map tracing)"}   # Exemplar's Whole model, the Model from sequence source   # joined input switch, 3D gallery (jobeach.py)


def guide(name):
    with open(os.path.join(DOCS, name + ".md"), encoding="utf-8") as f:
        return f.read()


def test_gpu_locks_guide_names_what_exists():
    """docs/gpu-locks.md: its environment variables, settings and form labels are the code's."""
    from celeris import gpulock, scheduler
    md = guide("gpu-locks")
    assert "gpu-locks" in mdpage.DOCS and mdpage.page("gpu-locks")
    assert re.findall(r"CELERIS_[A-Z_]+", md) and set(re.findall(r"CELERIS_[A-Z_]+", md)) == {"CELERIS_GPU_LOCKS"}
    assert gpulock.DEFAULT_DIR in md and f"up to {gpulock.MAX_SLOTS} slots" in md
    assert set(scheduler.GPU_PARAMS) <= set(re.findall(r"`([a-z_]+)`", md))     # a job's own parameters
    for k in ("jobs_per_gpu", "job_jobs_per_gpu", "gpu_busy_ok", "exclude_gpus"):
        assert uimeta.LANE_FIELDS[k]["label"] in md, k                         # the form's and the page's words
    assert f"{gpulock.SHARE_MIN_FREE_GB:.0f} GB free" in md and f"{gpulock.FOREIGN_MIN_GB:.0f} GB" in md
    for wait in ("left out on this machine", "another program in use", "waiting longer"):     # what a job's card says
        assert wait in md and wait in open(gpulock.__file__, encoding="utf-8").read()


def headings(md):
    return {mdpage._slug(mdpage._inline(h)) for h in re.findall(r"^#{1,4}\s+(.*)$", md, re.M)}


def prose(md):
    """The guide without its fenced code blocks (Python examples are checked by eye, not here)."""
    return re.sub(r"```.*?```", "", md, flags=re.S)


@pytest.mark.parametrize("name", GUIDES)
def test_guide_exists_and_renders(name):
    md = guide(name)
    assert md.startswith("# ")
    html = mdpage.page(name)
    assert html and "<h2" in html and "back to the dashboard" in html
    for other, _ in mdpage.GUIDES:                          # each guide page links to the others
        assert other == name or f'href="/docs/{other}"' in html


def test_every_served_doc_renders():
    for name in mdpage.DOCS:
        assert mdpage.page(name), name


@pytest.mark.parametrize("name", GUIDES)
def test_setting_names_exist(name):
    """`snake_case` words in the guide's prose are settings (or inputs) of some job type."""
    words = set(re.findall(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`", prose(guide(name))))
    unknown = sorted(words - SETTINGS - INPUTS - NOT_SETTINGS)
    assert not unknown, f"{name}: not a setting of any job type: {unknown}"


@pytest.mark.parametrize("name", GUIDES)
def test_bold_names_are_presets_or_jobs(name):
    """A **bold** phrase is a built-in preset, a job type (its dashboard name), or a known button / label."""
    bold = {" ".join(b.split()) for b in re.findall(r"\*\*([^*]+)\*\*", prose(guide(name)))}
    unknown = sorted(b for b in bold if b not in PRESETS | PLAIN | LABELS | BOLD_OK)
    assert not unknown, f"{name}: neither a built-in preset nor a job type: {unknown}"


def test_presets_named_after_preset_exist():
    """'preset **X**' anywhere in the guides names a built-in preset."""
    for name in GUIDES:
        for x in re.findall(r"[Pp]reset\s+\*\*([^*]+)\*\*", guide(name)):
            assert " ".join(x.split()) in PRESETS, (name, x)


def test_every_job_type_has_a_guide_section():
    missing = sorted(set(SPECS) - set(mdpage.GUIDE_FOR))
    assert not missing, f"job types without a guide section (mdpage.GUIDE_FOR): {missing}"
    for t, ref in {**mdpage.GUIDE_FOR, **mdpage.HELICAL}.items():
        g, anchor = ref.split("#")
        assert g in GUIDES, (t, g)
        assert anchor in headings(guide(g)), f"{t}: no heading #{anchor} in {g}.md"


def test_section_guide_links_resolve():
    """A form section's Guide link points at an existing heading of a served guide."""
    for t, m in uimeta.TYPES.items():
        for sec in m.get("sections", ()):
            if sec.get("guide"):
                g, anchor = sec["guide"].removeprefix("/docs/").split("#")
                assert g in GUIDES and anchor in headings(guide(g)), (t, sec["name"], sec["guide"])


def test_job_types_carry_their_guide_link():
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    assert d["Refine3D"]["guide"] == "/docs/guide-spa#3d-refinement"
    assert d["Refine3D"]["guide_helical"].startswith("/docs/guide-helical#")
    assert d["TomoRefine3D"]["guide"].startswith("/docs/guide-sta#")


def test_cross_links_resolve():
    """[text](guide-x.md#anchor) links between the guides point at existing pages and headings."""
    for name in GUIDES:
        for target, anchor in re.findall(r"\]\(([\w-]+)\.md(?:#([\w-]+))?\)", guide(name)):
            assert target in mdpage.DOCS, (name, target)
            if anchor:
                assert anchor in headings(guide(target)), (name, target, anchor)


def test_links_work_where_the_files_are_read():
    """The guides and the wiki are also read as files (the repository on GitHub, linked from the README): every link
    to a document is a relative path to an existing file, never one of the dashboard's addresses (/docs/wiki/fsc
    leads nowhere there), and the dashboard turns those paths into its own addresses."""
    pages = [os.path.join(DOCS, f"{g}.md") for g in GUIDES]
    wiki = os.path.join(DOCS, "wiki")
    pages += [os.path.join(wiki, f) for f in sorted(os.listdir(wiki)) if f.endswith(".md")]
    bad = []
    for p in pages:
        text = re.sub(r"```.*?```", "", open(p, encoding="utf-8").read(), flags=re.S)
        for link in re.findall(r"\]\(((?:/docs/|\.\./|wiki/)?[\w./-]*\.md|/docs/(?:wiki/|guide-)[\w-]+)(?:#[\w-]*)?\)",
                               text):
            path = os.path.normpath(os.path.join(os.path.dirname(p), link))
            if link.startswith("/") or not os.path.isfile(path):
                bad.append((os.path.relpath(p, DOCS), link))
    assert not bad, bad
    for link, href in (("wiki/fsc.md#the-mask-edge-check-core-and-edge-shell",
                        "/docs/wiki/fsc#the-mask-edge-check-core-and-edge-shell"),
                       ("../guide-spa.md#live-mode", "/docs/guide-spa#live-mode"), ("wiki/index.md", "/docs/wiki/index"),
                       ("wiki/no-such-page.md", "wiki/no-such-page.md")):
        assert f'href="{href}"' in mdpage.to_html(f"[x]({link})"), link


SOURCE = "\n".join(open(os.path.join(dp, f), encoding="utf-8").read() for dp, _, fs in
                   os.walk(os.path.join(os.path.dirname(DOCS), "celeris")) for f in fs if f.endswith((".py", ".js")))


@pytest.mark.parametrize("name", mdpage.AGENT_DOCS)
def test_agent_docs_name_what_exists(name):
    """docs/agent-*.md (instructions for AI agents): every `snake_case` name is a setting, an input, or appears in the
    code (a summary key, an API / MCP name), every **bold** phrase is a preset, job type or form label as in the
    guides, links resolve, and the page is served."""
    md = guide(name)
    assert name in mdpage.DOCS and mdpage.page(name)
    words = set(re.findall(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`", prose(md)))
    unknown = sorted(w for w in words - SETTINGS - INPUTS if not re.search(r"\b" + w + r"\b", SOURCE))
    assert not unknown, f"{name}: names the code does not have: {unknown}"
    bold = {" ".join(b.split()) for b in re.findall(r"\*\*([^*]+)\*\*", prose(md))}
    unknown = sorted(b for b in bold if b not in PRESETS | PLAIN | LABELS | BOLD_OK)
    assert not unknown, f"{name}: neither a built-in preset nor a job type: {unknown}"
    for target, anchor in re.findall(r"\]\(([\w-]+)\.md(?:#([\w-]+))?\)", md):
        assert target in mdpage.DOCS, (name, target)
        if anchor:
            assert anchor in headings(guide(target)), (name, target, anchor)
    for anchor in re.findall(r"\]\(#([\w-]+)\)", md):
        assert anchor in headings(md), (name, anchor)


def test_page_credits_its_author():
    """Our credits, our laboratory, the code and the licence are on every dashboard page."""
    html = open(os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "project.html"), encoding="utf-8").read()
    for s in ("Developed by Dawid S. Zyla", "https://zylalab.org", "https://github.com/dzyla/celeris", "blob/main/LICENSE"):
        assert s in html


def test_map_tool_operations_exist():
    """A guide or wiki page that names a Map tools (VolumeTools) operation as "operation `x`" or "the `x` operation"
    names one the job accepts (the tutorial guide said `align_maps`, which the job refuses: the operation is `align`)."""
    from celeris.voltools import OPERATIONS
    pages = [os.path.join(DOCS, n + ".md") for n in mdpage.DOCS]
    wiki = os.path.join(DOCS, "wiki")
    pages += [os.path.join(wiki, f) for f in os.listdir(wiki) if f.endswith(".md")]
    named = []
    for p in pages:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            md = f.read()
        for w in re.findall(r"operation `([a-z_]+)`|`([a-z_]+)` operation", md):
            named.append((os.path.basename(p), w[0] or w[1]))
    assert named, "no operation named in the docs: the pattern no longer matches them"
    bad = [(p, w) for p, w in named if w not in OPERATIONS]
    assert not bad, f"operations Map tools does not have (one of {OPERATIONS}): {bad}"
