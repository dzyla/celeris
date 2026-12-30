# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The plain-language catalog (uimeta.py) covers every job type, setting and input of jobs.registry() and
moviejobs.movie_registry(), with valid levels, groups and choices. No GPU."""
import dataclasses

import pytest

from celeris import jobs, jobspec, moviejobs, uimeta

SPECS = {**moviejobs.movie_registry(), **jobs.registry()}


def test_every_type_is_in_a_group():
    grouped = [t for _, ts in uimeta.GROUPS for t in ts]
    assert len(grouped) == len(set(grouped)), "a type is in two groups"
    assert set(grouped) == set(SPECS), (sorted(set(SPECS) - set(grouped)), sorted(set(grouped) - set(SPECS)))
    assert set(uimeta.TYPES) == set(SPECS), (sorted(set(SPECS) - set(uimeta.TYPES)),
                                             sorted(set(uimeta.TYPES) - set(SPECS)))


@pytest.mark.parametrize("t", sorted(SPECS))
def test_type_entry(t):
    sp, m = SPECS[t], uimeta.TYPES[t]
    for k in ("name", "blurb", "needs"):
        assert isinstance(m.get(k), str) and m[k].strip(), f"{t}: {k}"
    names = [f.name for f in dataclasses.fields(sp.settings)]
    missing = [n for n in names if n not in m["fields"]]
    extra = [n for n in m["fields"] if n not in names]
    assert not missing and not extra, f"{t}: settings without an entry {missing}, entries without a setting {extra}"
    kinds = {f["name"]: f["kind"] for f in jobspec.schema(sp.settings)}
    defaults = {f["name"]: f["default"] for f in jobspec.schema(sp.settings)}
    for n, e in m["fields"].items():
        assert e["label"].strip() and e["help"].strip(), f"{t}.{n}"
        assert e["level"] in ("basic", "advanced"), f"{t}.{n}"
        assert e["level"] == "basic" or e["section"], f"{t}.{n}: an advanced setting needs a section"
        if "choices" in e:
            vals = [c[0] for c in e["choices"]]
            assert all(len(c) == 2 for c in e["choices"]), f"{t}.{n}"
            d = defaults[n]
            if kinds[n] != "list" and not e.get("free") and d is not None:
                assert d in vals, f"{t}.{n}: default {d!r} not among the choices {vals}"
    # a required setting (no default) must be shown to every user
    required = [f.name for f in dataclasses.fields(sp.settings)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    assert all(m["fields"][n]["level"] == "basic" for n in required), f"{t}: required settings must be basic"
    ins = [i.name for i in sp.inputs]
    assert sorted(m["inputs"]) == sorted(ins), f"{t}: inputs {ins} vs entries {sorted(m['inputs'])}"
    for n, e in m["inputs"].items():
        assert e["label"].strip() and e["help"].strip(), f"{t} input {n}"


@pytest.mark.parametrize("t", sorted(k for k, v in uimeta.TYPES.items() if v.get("sections")))
def test_form_sections(t):
    """Every advanced setting of a form with foldable sections is in one of them, each section has its line of help."""
    m = uimeta.TYPES[t]
    names = [s["name"] for s in m["sections"]]
    assert len(names) == len(set(names))
    assert all(s["help"].strip() for s in m["sections"])
    adv = {k: e["section"] for k, e in m["fields"].items() if e["level"] == "advanced"}
    assert not {k: v for k, v in adv.items() if v not in names}, "an advanced setting outside the listed sections"
    assert set(adv.values()) == set(names), "a section without settings"
    assert len(names) <= 11


def test_refine3d_form():
    """No setting lost; a beginner sees few; every helical setting apart behind its switch; its preset cards."""
    from celeris import jobpresets
    m = uimeta.TYPES["Refine3D"]
    assert sorted(m["fields"]) == sorted(f.name for f in dataclasses.fields(jobs.Refine3DSettings))
    assert sum(e["level"] == "basic" for e in m["fields"].values()) <= 6   # sym, mask, local_reg, insertion; reference_class / classes only with a class input
    apart = [s for s in m["sections"] if s.get("apart")]
    assert [s["name"] for s in apart] == ["Helical"] and apart[0]["switch"]
    for k, e in m["fields"].items():
        assert (e["section"] == "Helical") == k.startswith("helical_"), k
    assert "goals" not in m                         # one pattern for every type: the preset cards (presets.js)
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(jobs.registry()["Refine3D"])])}["Refine3D"]
    assert d["sections"][0]["name"] == "Symmetry and starting map"
    assert [p["name"] for p in d["presets"]] == [p["name"] for p in jobpresets.BUILTIN if p["type"] == "Refine3D"]
    assert all(p["when"] and len(p["when"]) <= 120 for p in d["presets"]) and d["default_when"]


def test_annotate():
    out = uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])
    assert [d["order"] for d in out] == sorted(d["order"] for d in out)
    assert [d["type"] for d in out] == [t for _, ts in uimeta.GROUPS for t in ts]
    assert [d["group_order"] for d in out] == sorted(d["group_order"] for d in out)
    r = {d["type"]: d for d in out}["Refine3D"]
    assert r["name"] == "3D refinement" and r["group"] == "3D"
    s = {f["name"]: f for f in r["settings"]}
    assert s["sym"]["level"] == "basic" and s["sym"]["default"] == "C1" and s["sym"]["code_help"]
    assert r["inputs"][1]["label"] and r["inputs"][1]["optional"] and r["inputs"][1]["types"]
    # a type, setting or input missing from the catalog still works
    d = uimeta.annotate([dict(type="NewJob", title="a new job", inputs=[dict(name="particles", doc="ptcls")],
                              settings=[dict(name="box_a", kind="float", default=0.0, help="the box")])])[0]
    assert d["name"] == "NewJob" and d["group"] == uimeta.FALLBACK_GROUP and d["blurb"] == "a new job"
    assert d["settings"][0]["label"] == "Box (Å)" and d["settings"][0]["help"] == "the box"
    assert d["inputs"][0]["label"] == "Particles"
    assert uimeta.display_name("Select") == "Select classes" and uimeta.display_name("MotionCtf").startswith("Motion")
    model = next(x for x in out if x["type"] == "ModelFromSequence")
    fasta = next(x for x in model["settings"] if x["name"] == "fasta")
    assert fasta["level"] == "basic" and fasta["multiline"] and fasta["kind"] == "str"


def test_structor_symmetry_help_describes_assignment_and_per_copy_traces():
    form, = uimeta.annotate([jobspec.describe(SPECS["Structor"])])
    help_text = next(f["help"] for f in form["settings"] if f["name"] == "symmetry")
    assert "assign fragments" in help_text
    assert "sequence labels" in help_text
    assert "each copy is built from its own trace" in help_text.lower()


def test_structor_symmetry_help_explains_helical_sample_override():
    form, = uimeta.annotate([jobspec.describe(SPECS["Structor"])])
    help_text = next(f["help"] for f in form["settings"] if f["name"] == "symmetry")
    assert "skips the point group for a helical sample" in help_text
    assert "Choose a point group explicitly" in help_text


def test_hidden_settings():
    """uimeta.HIDDEN_SETTINGS: research options whose record says they did not help are left off the form (level
    "hidden" with the reason) but stay settings - coerce takes a non-default value (API, MCP, records), and the form
    carries a copied job's value as a hidden input (a bool read by its value, not .checked)."""
    out = {d["type"]: d for d in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    for t, fields in uimeta.HIDDEN_SETTINGS.items():
        assert t in SPECS, t
        sch = {s["name"]: s for s in jobspec.schema(SPECS[t].settings)}
        drawn = {s["name"]: s for s in out[t]["settings"]}
        for n, why in fields.items():
            assert n in sch and not sch[n].get("unsupported"), f"{t}.{n}"
            assert why.startswith("Hidden from the form") and len(why) > 40, f"{t}.{n}"
            assert drawn[n]["level"] == "hidden" and drawn[n]["hidden_why"] == why
            d = sch[n]["default"]
            other = (not d) if isinstance(d, bool) else (d + 1 if isinstance(d, (int, float)) else d)
            jobspec.coerce(SPECS[t].settings, {n: other})          # still a setting the API may give
    assert out["Refine3D"]["settings"] and not any(s["level"] == "hidden" for s in out["Class3D"]["settings"])
    import os
    web = os.path.join(os.path.dirname(uimeta.__file__), "web")
    dash = open(os.path.join(web, "dash.js"), encoding="utf-8").read()
    assert "owned.has(f.name) || f.level === 'hidden'" in dash
    assert "f.kind === 'bool' && el.type !== 'hidden' ? el.checked" in dash


def test_hidden_types():
    """uimeta.HIDDEN: a registered type (its old jobs still open and rerun) marked hidden with a reason by annotate; the
    New job list (dash.js jobPicker) and the command palette leave it out."""
    assert set(uimeta.HIDDEN) <= set(SPECS) and "HelicalScan" in uimeta.HIDDEN
    out = {d["type"]: d for d in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    assert out["HelicalScan"]["hidden"] and "Helical symmetry" in out["HelicalScan"]["hidden_why"]
    assert not out["Modes3D"].get("hidden")
    import os
    web = os.path.join(os.path.dirname(uimeta.__file__), "web")
    dash = open(os.path.join(web, "dash.js"), encoding="utf-8").read()
    pal = open(os.path.join(web, "palette.js"), encoding="utf-8").read()
    assert "filter(t => !t.hidden &&" in dash and "!t.hidden" in pal
    # the Next suggestions (job page, New job from a source, home page) all go through inputs.js shownSuggestion
    inputs = open(os.path.join(web, "inputs.js"), encoding="utf-8").read()
    pages = open(os.path.join(web, "pages.js"), encoding="utf-8").read()
    assert "types[x.type] && !types[x.type].hidden" in inputs
    assert dash.count(".filter(shownSuggestion)") == 2 and ".filter(shownSuggestion)" in pages


def test_maturity_explicit_for_every_type():
    """Every registered job type has its own MATURITY entry: a new type must state its level, never fall to alpha by
    default."""
    missing = sorted(set(SPECS) - set(uimeta.MATURITY))
    assert not missing, f"job types without an explicit uimeta.MATURITY entry: {missing}"
    for t, (lv, key) in uimeta.MATURITY.items():
        assert lv in uimeta.LEVELS, (t, lv)
        assert key is None or key in uimeta.EXPERIMENTAL_WHY, (t, key)


def test_maturity_levels():
    """Every job type has a level (uimeta.MATURITY, every type listed) with what it rests on; the experimental ones
    are the areas README's Status and limitations names, and the New job list / the form show them (dash.js)."""
    assert set(uimeta.MATURITY) <= set(SPECS), sorted(set(uimeta.MATURITY) - set(SPECS))
    out = {d["type"]: d for d in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    assert all(d["maturity"] in uimeta.LEVELS and d["maturity_why"] for d in out.values())
    exp = {t for t, d in out.items() if d["maturity"] == "experimental"}
    assert {"FitModel", "TomoRefine3D", "HelicalSearch", "MultiBody"} <= exp
    # StatePathway: experimental until its noise model and calibration are measured; the job's
    # summary, its wiki page and the guide say so too
    assert "StatePathway" in exp
    from celeris import statepath
    assert "not yet calibrated" in statepath.EXPERIMENTAL_NOTE
    assert out["RefineModel"]["maturity"] == "alpha" and out["ModelValidate"]["maturity"] == "alpha"
    assert out["Refine3D"]["maturity"] == "alpha" and out["Class2D"]["maturity"] == "alpha"
    assert uimeta.maturity("NoSuchType")[0] == "experimental" and out["PlaceMolecules"]["maturity_why"].startswith("Tomography")
    assert all(t.startswith("Tomo") for t in SPECS if t.startswith("Tomo") and t in exp)
    assert {t for t in SPECS if t.startswith("Tomo")} <= exp
    import os
    readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md"), encoding="utf-8").read()  # (the repository's: an installed wheel holds none)
    lim = readme[readme.index("## Status and limitations"):]
    for word in ("Atomic-model", "Tomography", "Multi-body", "helical"):
        assert word in lim, word
    dash = open(os.path.join(os.path.dirname(uimeta.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert dash.count("t.maturity === 'experimental'") == 2 and "jtlevel" in dash


def test_hidden_choices():
    """uimeta.HIDDEN_CHOICES: rejected choices leave the form's list (hidden_choices, with the reason) but stay valid
    for coerce / API / MCP; the form offers one only to a job that holds it (dash.js)."""
    out = {d["type"]: d for d in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    for t, fields in uimeta.HIDDEN_CHOICES.items():
        drawn = {s["name"]: s for s in out[t]["settings"]}
        for n, vals in fields.items():
            f = drawn[n]
            offered = [c[0] for c in f["choices"]]
            assert not set(vals) & set(offered) and f["default"] in offered, (t, n)
            assert {c[0]: c[2] for c in f["hidden_choices"]} == vals
            for v, why in vals.items():
                assert why.startswith("Hidden from the list") and len(why) > 30
                assert jobspec.coerce(SPECS[t].settings, {n: v}) == {n: v}          # still a value the API may give
    import os
    dash = open(os.path.join(os.path.dirname(uimeta.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert "(f.hidden_choices || []).filter(([cv]) => String(cv) === String(sv))" in dash
