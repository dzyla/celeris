# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The New job form's symmetry from the input refinement (inputs.js contextSettings / symChip; the context's from_sym):
filled where the field holds the default, said beside it as "from job NNN"; a symmetry the form was opened with, a
preset's or one typed (dataset.given) is kept. Node, no browser."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

JS = Path(__file__).resolve().parents[1] / "celeris" / "web" / "inputs.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run(body):
    src = """
const fs = require('fs'), vm = require('vm');
const elements = {};
function el(extra) {
  return Object.assign({value: '', dataset: {}, hidden: false, classList: {add() {}, remove() {}, toggle() {}},
    closest: () => null, dispatchEvent() {}, addEventListener() {}, remove() { for (const k in elements) if (elements[k] === this) delete elements[k]; },
    insertAdjacentElement(_, x) { elements['#' + x.id] = x; x.previousElementSibling = this; }}, extra || {});
}
const document = {createElement: tag => el({tagName: tag.toUpperCase()}), querySelector: () => null};
let answer = {};
const context = vm.createContext({
  $: id => elements[id] || null, esc: s => String(s ?? ''), jobs: [], types: {}, document, el, elements,
  api: async () => answer, setAnswer: a => { answer = a; },
  presetSetField: (type, f, v) => { elements['#f_' + f.name].value = String(v); },
  tname: t => t, Event: class {constructor(type) {this.type = type;}},
});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
Promise.resolve(vm.runInContext(process.argv[2], context)).then(r => process.stdout.write(JSON.stringify(r)));
"""
    r = subprocess.run([NODE, "-e", src, str(JS), body], capture_output=True, text=True, timeout=10, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


CASE = """(async () => {
  const t = {type: 'Class3D', inputs: [{name: 'particles', kind: 'particles'}],
             settings: [{name: 'sym', default: 'C1'}, {name: 'n_classes', default: 3}]};
  elements['#in_particles'] = el({value: '12'});
  elements['#f_sym'] = el({value: 'C1'});
  elements['#f_n_classes'] = el({value: '3'});
  GIVEN
  setAnswer({settings: {sym: 'D2'}, why: {sym: '012_refine3d ran in D2'}, from_sym: ['sym'], sym_source: '012'});
  await contextSettings(t);
  const chip = elements['#symchip'];
  return {sym: elements['#f_sym'].value, chip: chip && !chip.hidden ? chip.textContent : ''};
})()"""


def test_a_form_on_a_refinement_starts_with_its_symmetry_and_says_from_which_job():
    out = run(CASE.replace("GIVEN", ""))
    assert out == {"sym": "D2", "chip": "from job 012"}


def test_a_symmetry_given_to_the_form_or_typed_is_kept():
    """A copied job's or a preset's C1, or C1 typed (dataset.given): kept, and not labelled as the input's."""
    out = run(CASE.replace("GIVEN", "elements['#f_sym'].dataset.given = '1';"))
    assert out["sym"] == "C1" and "from job" not in out["chip"]


def test_a_value_typed_after_the_fill_is_not_labelled_as_the_inputs():
    out = run(CASE.replace("GIVEN", "").replace("const chip = elements['#symchip'];",
                           "elements['#f_sym'].value = 'C4'; elements['#f_sym'].dataset.given = '1'; symChip(t);"
                           " const chip = elements['#symchip'];"))
    assert out["sym"] == "C4" and "from job" not in out["chip"]


def test_a_symmetry_you_chose_stays_when_the_next_input_says_none():
    out = run(CASE.replace("GIVEN", "").replace("const chip = elements['#symchip'];",
                           "elements['#f_sym'].dataset.given = '1';"
                           " setAnswer({settings: {}, why: {}, from_sym: [], sym_source: ''}); await contextSettings(t);"
                           " const chip = elements['#symchip'];"))
    assert out["sym"] == "D2"


def test_a_helical_form_takes_no_point_group():
    out = run(CASE.replace("GIVEN", "elements['#f_helical_rise_a'] = el({value: '4.75'});"))
    assert out == {"sym": "C1", "chip": ""}


EACH = """(() => {
  const t = {type: 'Refine3D', inputs: [{name: 'particles', kind: 'particles', join: true}],
             settings: [{name: 'sym', default: 'C1'}, {name: 'n_iter', default: 10}]};
  elements['#in_particles'] = el({value: '12:1, 12:2', dataset: {each: 'EACH'}});
  elements['#f_sym'] = el({value: 'C1'});
  GIVEN
  return formSettingsToSend(t, {sym: elements['#f_sym'].value, n_iter: '10'});
})()"""


def test_one_job_per_class_leaves_a_symmetry_not_given_to_each_jobs_input():
    """One job per class (jobeach): the symmetry field's value is not sent unless given (typed, chosen, copied, a
    preset's), so each job takes its own input refinement's (jobeach.plan), as the API and MCP do."""
    assert run(EACH.replace("EACH", "1").replace("GIVEN", "")) == {"n_iter": "10"}


def test_one_job_per_class_keeps_a_symmetry_given_and_a_joined_job_sends_it():
    for given in ("'1'", "'preset'"):
        out = run(EACH.replace("EACH", "1").replace("GIVEN", f"elements['#f_sym'].dataset.given = {given};"))
        assert out == {"sym": "C1", "n_iter": "10"}
    assert run(EACH.replace("EACH", "0").replace("GIVEN", "")) == {"sym": "C1", "n_iter": "10"}


WEB = JS.parent


def run_script(name, body):
    """A page script other than inputs.js, loaded alone with the few page globals it touches."""
    src = """
const fs = require('fs'), vm = require('vm');
const elements = {};
function el(extra) {
  return Object.assign({value: '', dataset: {}, classList: {add() {}, remove() {}, contains: () => false},
    closest: () => null, dispatchEvent() {}, addEventListener() {}, querySelectorAll: () => []}, extra || {});
}
const document = {readyState: 'loading', addEventListener() {}, head: {appendChild() {}, insertAdjacentHTML() {}},
  createElement: () => el(), getElementById: id => elements['#' + id] || null, querySelector: () => null};
const window = {addEventListener() {}};
const context = vm.createContext({$: id => elements[id] || null, document, window, el, elements, localStorage: {getItem: () => null},
  Event: class {constructor(type) {this.type = type;}}});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
process.stdout.write(JSON.stringify(vm.runInContext(process.argv[2], context)));
"""
    r = subprocess.run([NODE, "-e", src, str(WEB / name), body], capture_output=True, text=True, timeout=10,
                       encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_the_samples_symmetry_chosen_in_the_form_is_yours():
    """The sample's point group put in the field by its button: given (kept, sent with one job per class)."""
    out = run_script("samplepick.js", "elements['#f_sym'] = el({value: 'C1'}); window.CelerisSample.setField('sym', 'D7');"
                                      " ({v: elements['#f_sym'].value, given: elements['#f_sym'].dataset.given || ''})")
    assert out == {"v": "D7", "given": "1"}


def test_a_draft_keeps_a_symmetry_given_and_not_the_inputs():
    """A draft opened again marks a saved symmetry as given: the inputs' symmetry is not saved (found again)."""
    body = ("const t = {settings: [{name: 'sym'}, {name: 'n_iter'}], inputs: []};"
            " elements['#f_sym'] = el({value: 'D2'}); elements['#f_n_iter'] = el({value: '10'});"
            " const a = window.CelerisDrafts.capture(t, 'Refine3D');"
            " elements['#f_sym'].dataset.given = '1'; const b = window.CelerisDrafts.capture(t, 'Refine3D');"
            " ({a: 'sym' in a, b: b.sym, n: a.n_iter})")
    assert run_script("drafts.js", body) == {"a": False, "b": "D2", "n": "10"}
