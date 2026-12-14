# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What choosing a preset does to a job form (web/presetmerge.js, run with node): only the settings a preset names are
written; what the last preset wrote and the next one does not goes back to what the user had before it (or its
default), unless the user changed it since; "No preset" undoes it the same way. The page itself is checked in a browser
(applying a preset must not reset symmetry, masks and typed values to their defaults)."""
import json
import os
import shutil
import subprocess

import pytest

JS = os.path.join(os.path.dirname(__file__), os.pardir, "celeris", "web", "presetmerge.js")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")

# a small form: a model of the dashboard's (settings as the form reads them: strings, booleans)
DEFAULTS = {"sym": "C1", "n_iter": 10, "marginalize": 0, "ref_denmod": False, "max_res_a": 0.0, "local_res": True,
            "mask": "auto"}
HIGH = {"marginalize": 4, "ref_denmod": True}
FAST = {"max_res_a": 6.0, "local_res": False}


class Form:
    """The form's values and its preset layer, driven through presetmerge.js as presets.js drives it."""

    def __init__(self, **typed):
        self.cur = {k: (v if isinstance(v, bool) else str(v)) for k, v in DEFAULTS.items()}
        self.cur.update({k: (v if isinstance(v, bool) else str(v)) for k, v in typed.items()})
        self.layer = {}

    def choose(self, values):
        r = run("return M.plan(D.layer, D.cur, D.values, D.defaults);",
                dict(layer=self.layer, cur=self.cur, values=values, defaults=DEFAULTS))
        for k, v in r["writes"].items():                     # the form shows what was written, as the form reads it
            self.cur[k] = v if isinstance(v, bool) else "" if v is None else str(v)
        self.layer = {"base": r["base"], "set": {k: self.cur[k] for k in r["mine"]}}
        return r

    def type(self, **kw):
        self.cur.update({k: (v if isinstance(v, bool) else str(v)) for k, v in kw.items()})


def run(body, data=None):
    src = ("const M = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, os.path.abspath(JS)], input=json.dumps(data), capture_output=True, text=True,
                       timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_paste_structor_settings_leaves_out_the_start_file():
    out = run("return M.pasteValues(D, 'Structor', [{name: 'start_file'}, {name: 'iters'}]);",
              {"type": "Structor", "settings": {"start_file": "/project-a/model.cif", "iters": 4}})
    assert out["values"] == {"iters": 4}
    assert [item["name"] for item in out["skipped"]] == ["start_file"]


def test_a_preset_writes_only_the_settings_it_names():
    f = Form(sym="D2", mask="static", n_iter=14, marginalize=2)
    typed = dict(f.cur)
    r = f.choose(HIGH)
    assert sorted(r["writes"]) == ["marginalize", "ref_denmod"] and sorted(r["mine"]) == ["marginalize", "ref_denmod"]
    assert f.cur == {**typed, "marginalize": "4", "ref_denmod": True}
    assert r["base"] == {"marginalize": "2", "ref_denmod": False}            # what the user had there


def test_another_preset_puts_back_what_the_first_one_changed():
    f = Form(sym="D2", marginalize=2)
    typed = dict(f.cur)
    f.choose(HIGH)
    r = f.choose(FAST)
    assert sorted(r["restored"]) == ["marginalize", "ref_denmod"] and r["kept"] == []
    assert f.cur == {**typed, "max_res_a": "6", "local_res": False}       # the user's 2, not the default 0
    r = f.choose({})                                                         # No preset
    assert f.cur == typed and f.layer == {"base": {}, "set": {}}
    assert sorted(r["restored"]) == ["local_res", "max_res_a"]


def test_what_the_user_changes_after_a_preset_stays_theirs():
    f = Form(sym="D2")
    f.choose(HIGH)
    f.type(marginalize=3, n_iter=20)                                         # after the preset
    r = f.choose(FAST)
    assert r["kept"] == ["marginalize"] and f.cur["marginalize"] == "3" and f.cur["n_iter"] == "20"
    assert f.cur["ref_denmod"] is False                                      # untouched since: back to before
    f.choose({})
    assert f.cur["marginalize"] == "3" and float(f.cur["max_res_a"]) == 0 and f.cur["sym"] == "D2"


def test_a_second_preset_naming_the_same_setting_keeps_the_first_base():
    f = Form(marginalize=2)
    f.choose(HIGH)
    f.choose({"marginalize": 8})
    assert f.cur["marginalize"] == "8" and f.layer["base"]["marginalize"] == "2"
    f.choose({})
    assert f.cur["marginalize"] == "2"
    f = Form(marginalize=2)                                                  # typed over the preset, then another one
    f.choose(HIGH)
    f.type(marginalize=5)
    f.choose({"marginalize": 8})
    f.choose({})
    assert f.cur["marginalize"] == "5"                                       # the value it had when it was overwritten


def test_null_is_the_default_and_the_same_preset_twice_is_one():
    f = Form(max_res_a=9)
    f.choose({"max_res_a": None})
    assert f.cur["max_res_a"] == "0"
    f.choose({"max_res_a": None})
    f.choose({})
    assert f.cur["max_res_a"] == "9"


def test_values_compare_as_the_form_reads_them():
    assert run("return [M.same('10', 10), M.same('1.0', 1), M.same(true, 'true'), M.same('a, b', 'a,b'),"
               " M.same(['a', 'b'], 'a,b'), M.same('', 0), M.same(false, ''), M.same('C1', 'D2')];") == \
        [True, True, True, True, True, False, False, False]


def test_special_values_are_added_after_the_chosen_ones_and_taken_out_again():
    cur = {"in:references": "12, 14"}
    r = run("const v = M.withSpecial(M.startOf({}, D.cur, 'in:references'), ['decoy', 'decoy']).join(', ');"
            "const p = M.plan({}, D.cur, {'in:references': v}, {});"
            "const now = {'in:references': p.writes['in:references']};"
            "const layer = {base: p.base, set: {'in:references': now['in:references']}};"
            "const again = M.withSpecial(M.startOf(layer, now, 'in:references'), ['decoy']).join(', ');"
            "const undo = M.plan(layer, now, {}, {});"
            "return [v, again, undo.writes['in:references']];", dict(cur=cur))
    assert r == ["12, 14, decoy, decoy", "12, 14, decoy", "12, 14"]


# ------------------------------------------------------------------ the active card (PresetMerge.status, presets.js)
PRESETS = [dict(name="High resolution", scope="builtin", values=HIGH),
           dict(name="Fast look", scope="builtin", values=FAST),
           dict(name="Higher", scope="user", values={**HIGH, "n_iter": 20})]


def status(cur, applied="", written=None, pasted=False, scope=""):
    return run("return M.status(D.p, D.a, D.s, D.w, D.c, D.d, D.x);",
               dict(p=PRESETS, a=applied, s=scope, w=written or {}, c=cur, d=DEFAULTS, x=pasted))


def test_the_active_card_is_the_chosen_preset_then_changed_when_the_user_changes_its_fields():
    f = Form(sym="D2")
    f.choose(HIGH)
    written = {k: f.cur[k] for k in f.layer["set"]}
    assert status(f.cur, "High resolution", written)["how"] == "applied"
    f.type(n_iter=12)                                                        # not the preset's: still applied
    assert status(f.cur, "High resolution", written)["how"] == "applied"
    f.type(marginalize=2)
    s = status(f.cur, "High resolution", written)
    assert s["how"] == "changed" and s["changed"] == ["marginalize"] and s["on"] == "High resolution"
    assert status(f.cur, pasted=True)["how"] == "pasted"


def test_an_edit_form_shows_the_preset_its_settings_match():
    f = Form()
    assert status(f.cur) == dict(on="Default", scope="default", how="default", changed=[])
    assert status({**f.cur, "max_res_a": ""})["how"] == "default"          # an empty field: its default 0
    assert status({**f.cur, "n_iter": ""})["how"] == "default"             # ... also a non-zero default (10), as coerce
    f.type(marginalize=4, ref_denmod=True, sym="D2")                       # a job made with High resolution, in D2
    s = status(f.cur)
    assert (s["on"], s["how"], s["changed"]) == ("High resolution", "match", ["sym"])
    f.type(n_iter=20)                                                        # the user preset holds more of them
    assert status(f.cur)["on"] == "Higher" and status(f.cur)["scope"] == "user"
    f.type(marginalize=3)                                                    # no preset holds these
    s = status(f.cur)
    assert s["how"] == "custom" and s["on"] == "" and sorted(s["changed"]) == ["marginalize", "n_iter", "ref_denmod", "sym"]
