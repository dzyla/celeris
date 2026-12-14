# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle stacks on disk (uimeta.PARTICLE_FORMAT + web/stackfmt.js): one form choice that writes the stored
particle_format and, for MRC, dtype - old jobs' values shown as the matching option; the catalog's options agree with
the job settings and with Project > Compute & storage (particlestore.DESCRIBE). The JS runs in node."""
import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from celeris import jobs, jobspec, moviejobs, particlestore, uimeta

JS = Path(__file__).resolve().parents[1] / "celeris" / "web" / "stackfmt.js"
SPECS = {**moviejobs.movie_registry(), **jobs.registry()}
WRITERS = sorted(t for t, sp in SPECS.items() if "particle_format" in {f.name for f in dataclasses.fields(sp.settings)})
node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_writers_have_the_one_choice():
    assert {"Extract", "Polish", "Subtract", "SubParticles", "ImportParticles", "RefineChain"} <= set(WRITERS)
    for t in WRITERS:
        names = {f.name for f in dataclasses.fields(SPECS[t].settings)}
        defaults = {f["name"]: f["default"] for f in jobspec.schema(SPECS[t].settings)}
        m = uimeta.TYPES[t]["fields"]
        f = m["particle_format"]
        opts = f["stack_options"]
        assert f["label"] == "Particle stacks on disk", t
        # every stored value has an option and every option a stored value the job accepts
        assert {o["format"] for o in opts} == {c[0] for c in f["choices"]} <= set(particlestore.FORMATS) | {"project"}
        assert defaults["particle_format"] in {o["format"] for o in opts}, t
        assert len(opts) == len({(o["format"], o["dtype"]) for o in opts}), t
        mrc = sorted(o["dtype"] for o in opts if o["format"] == "mrcs")
        if "dtype" in names:          # the job's MRC precision is chosen in the same control, not as a row of its own
            assert m["dtype"].get("part_of") == "particle_format" and m["dtype"]["section"] == f["section"], t
            assert mrc == ["float16", "float32"] and defaults["dtype"] == "float16", t
            assert {c[0] for c in m["dtype"]["choices"]} == {"float16", "float32"}, t
        else:                         # no dtype: its MRC stacks are 16-bit, no 32-bit row
            assert mrc == ["float16"], t
        assert all(o["dtype"] == "" for o in opts if o["format"] != "mrcs"), t
        assert all(o["title"] and o["note"] for o in opts), t
    # no other job's dtype claims a control
    for t, m in uimeta.TYPES.items():
        for n, e in m["fields"].items():
            if e.get("part_of"):
                assert t in WRITERS and n == "dtype" and e["part_of"] in m["fields"], (t, n)


def test_project_card_uses_the_same_words():
    for fmt, d in particlestore.DESCRIBE.items():
        assert d["title"].split(" (")[0] == uimeta.STACK_TITLES[fmt], fmt


def test_annotate_passes_the_control_to_the_form():
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(SPECS["Polish"])])}["Polish"]
    s = {f["name"]: f for f in d["settings"]}
    assert s["particle_format"]["stack_options"][0]["format"] == "project"
    assert s["dtype"]["part_of"] == "particle_format" and s["dtype"]["default"] == "float16"


def _node(expr):
    src = (f"const M = require({json.dumps(str(JS))}); const OPTS = {json.dumps(uimeta.STACK_OPTIONS)};"
           f"console.log(JSON.stringify({expr}));")
    return json.loads(subprocess.run(["node", "-e", src], capture_output=True, text=True, check=True, encoding="utf-8").stdout)


@node
def test_stored_values_pick_the_option():
    """Old jobs and API-made jobs: the stored pair shows as its option (a dtype under a compact format: the compact
    option, the dtype ignored as the job ignores it; MRC without a dtype: 16-bit, the default)."""
    rows = {(o["format"], o["dtype"]): i for i, o in enumerate(uimeta.STACK_OPTIONS)}
    for fmt, dt, want in [("mrcs", "float32", ("mrcs", "float32")), ("mrcs", "float16", ("mrcs", "float16")),
                          ("mrcs", "", ("mrcs", "float16")), ("int8-zstd", "float32", ("int8-zstd", "")),
                          ("int8", "float16", ("int8", "")), ("project", "float32", ("project", ""))]:
        assert _node(f"M.pick(OPTS, {json.dumps(fmt)}, {json.dumps(dt)})") == rows[want], (fmt, dt)
    assert _node("M.pick(OPTS, 'int4', 'float16')") == -1
    assert _node("M.projectTitle(OPTS, 'int8-zstd', 'float16')") == "Compact, int8 + zstd"
    assert _node("M.projectTitle(OPTS, 'mrcs', 'float32')") == "MRC, 32-bit"
    assert _node("M.projectTitle(OPTS, 'mrcs', '')") == "MRC, 16-bit"


@node
def test_html_keeps_both_settings():
    t = {"settings": [{"name": "dtype", "default": "float16", "part_of": "particle_format"},
                      {"name": "particle_format", "default": "project", "stack_options": uimeta.STACK_OPTIONS}]}
    expr = (f"(() => {{ const t = {json.dumps(t)}; const f = t.settings[1];"
            "return [M.html(t, f, 'mrcs', {dtype: 'float32'}), M.html(t, f, 'int4', {}), M.partOf(t, t.settings[0]),"
            " M.partOf(t, t.settings[1]), M.partOf({settings: [t.settings[0]]}, t.settings[0])]; })()")
    h32, unknown, part, own, alone = _node(expr)
    assert 'id="f_particle_format"' in h32 and 'type="hidden" id="f_dtype" value="float32"' in h32
    sel = [x for x in h32.split("<option")[1:] if "selected" in x]
    assert len(sel) == 1 and 'value="mrcs" data-dtype="float32"' in sel[0] and "MRC, 32-bit" in sel[0]
    assert h32.count('value="mrcs"') == 2
    # an unknown stored value is shown as it is, not silently replaced by the first option
    assert '<option value="int4" data-dtype="" selected>' in unknown
    assert part is True and own is False and alone is False


def test_an_unreadable_stack_says_why(tmp_path):
    """A stack that gives no images names the file and the reason: empty, truncated (size vs its header), or not a
    stack this code reads (e.g. a compact codec of a newer Celeris)."""
    import mrcfile
    import numpy as np
    from celeris.particlestore import open_stack
    empty = tmp_path / "e.mrcs"
    empty.write_bytes(b"")
    full = tmp_path / "t.mrcs"
    with mrcfile.new(str(full)) as m:
        m.set_data(np.zeros((5, 16, 16), np.float32))
    cut = tmp_path / "c.mrcs"
    cut.write_bytes(full.read_bytes()[:1024 + 3 * 16 * 16 * 4])
    other = tmp_path / "x.mrcs"
    other.write_bytes(b"\x28\xb5\x2f\xfd" + bytes(4000))
    for f, why in ((empty, "empty"), (cut, r"truncated.*4,096 bytes.*needs 6,144"), (other, "not an MRC stack")):
        with pytest.raises((ValueError, OSError), match=why):
            with open_stack(str(f)) as s:
                s.read()


def test_an_unreadable_stack_it_may_not_open(tmp_path, monkeypatch):
    """unreadable_stack when the file cannot be opened (permission denied): the file, its size and the reason."""
    import builtins
    from celeris.particlestore import unreadable_stack
    f = tmp_path / "p.mrcs"
    f.write_bytes(bytes(2048))
    real = builtins.open
    def denied(p, *a, **k):
        if str(p) == str(f):
            raise PermissionError(13, "Permission denied")
        return real(p, *a, **k)
    monkeypatch.setattr(builtins, "open", denied)
    msg = unreadable_stack(str(f))
    assert str(f) in msg and "2,048 bytes" in msg and "Permission denied" in msg
