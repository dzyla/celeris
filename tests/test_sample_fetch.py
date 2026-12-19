# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sample Fetch and project switching with saved records and a synthetic browser."""
import json
import os
import shutil
import subprocess

import pytest

from celeris import sample as sm
from celeris.project import Project

from test_sample import fixture_get, no_network  # noqa: F401


def test_fetch_fills_unset_copies_but_keeps_explicit_one(tmp_path):
    p = Project(str(tmp_path / "prj"))
    component = dict(name="Beta-galactosidase")
    sm.save(p, dict(components=[component]))
    r = sm.fetch(p, pdb="6CVM", get=fixture_get)
    assert r["sample"]["components"][0]["copies"] == 4
    assert r["derived"]["mass_da"] == pytest.approx(465825.6, abs=0.1)
    sm.save(p, dict(components=[dict(component, copies=1)]))
    r = sm.fetch(p, pdb="6CVM", get=fixture_get)
    assert r["sample"]["components"][0]["copies"] == 1


@pytest.mark.parametrize(("fasta", "copies", "expected"), [
    ("{0}", 0, 4), ("{0}", 1, 1), (">protein copies=1\n{0}", 0, 1), (">first\n{0}\n>second\n{0}", 0, 2),
], ids=["unset", "argument", "header", "repeated"])
def test_fetch_fills_only_unset_fasta_copy_counts(tmp_path, fasta, copies, expected):
    p = Project(str(tmp_path / "prj"))
    entity = fixture_get(f"{sm.RCSB}polymer_entity/6CVM/1")
    seq = entity["entity_poly"]["pdbx_seq_one_letter_code_can"]
    sm.add_fasta(p, fasta.format(seq), copies=copies)
    r = sm.fetch(p, pdb="6CVM", get=fixture_get)
    assert [(c["copies"], c["chains"]) for c in r["sample"]["components"]] == [(expected, "A, B, C, D")]


def test_python_fetch_saves_reference_metadata_only(tmp_path, monkeypatch):
    from celeris import api

    p = api.open(str(tmp_path / "prj"), create=True)
    monkeypatch.setattr(sm, "get_json", fixture_get)
    p.fetch_sample(emdb="7770")
    sample = sm.read(p.store)
    sample["ref_info"]["EMD-7770"]["contour"] = 0.25
    sm.save(p.store, sample)

    fetched, _, errors = p.fetch_sample(emdb="7770")
    assert not errors and fetched.ref_info["EMD-7770"]["contour"] == 0.52
    assert p.sample.ref_info["EMD-7770"]["contour"] == 0.52
    updated = p.sample.updated
    p.fetch_sample(emdb="7770")
    assert p.sample.updated == updated


def _sample_browser(script, data):
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    setup = r"""
const {readFileSync} = require('node:fs');
const {runInThisContext} = require('node:vm');
const input = JSON.parse(readFileSync(0, 'utf8'));
const dash = readFileSync(process.argv[1] + '/dash.js', 'utf8').split('const withProject =')[0];
const sample = readFileSync(process.argv[1] + '/samplepick.js', 'utf8');
const main = {}, host = {};
Object.defineProperty(host, 'innerHTML', {set(html) {
  const elements = new Map(), handlers = {};
  elements.set('#smpsave', {disabled: true});
  elements.set('#smpcol', {innerHTML: html.match(/<div id="smpcol">(.*?)<\/div>/s)[1]});
  const editor = {querySelector(key) {
    if (!elements.has(key)) elements.set(key, {focus() {}});
    return elements.get(key);
  }, querySelectorAll: () => [], addEventListener(name, fn) {handlers[name] = fn;}};
  host.querySelector = key => key === '.smped' ? editor : editor.querySelector(key);
  host.click = button => handlers.click({target: {closest: () => button}});
  host.input = (k, value) => handlers.input({target: {dataset: {k}, value, closest: () => ({dataset: {ci: 0}})}});
}});
const document = {readyState: 'loading', addEventListener() {},
  getElementById: key => key === 'smp-style' ? {} : null,
  querySelector: key => ({'#main': main, '#smphost': host}[key])};
Object.assign(globalThis, {document, window: globalThis});
runInThisContext(dash + '\n' + sample + '\n' + `(async (input, host) => {
  ${process.argv[2]}
})`)(input, host).catch(e => { console.error(e); process.exitCode = 1; });
"""
    r = subprocess.run([node, "-e", setup, os.path.join(os.path.dirname(sm.__file__), "web"), script],
                       input=json.dumps(data), capture_output=True, text=True, encoding="utf-8", timeout=15)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _sample_payload(sample):
    return dict(sample=sample, derived=sm.derived(sample), options=dict(particle_types=sm.PARTICLE_TYPES))


@pytest.mark.parametrize("copies", [None, 1], ids=["unset", "explicit"])
def test_sample_fetch_uses_form_copy_count(tmp_path, copies):
    record = _sample_browser(r"""
let submitted;
globalThis.api = async (url, body) => {
  if (!url.endsWith('/fetch')) return input.sample;
  submitted = body.sample;
  return {sample: submitted, filled: [], errors: []};
};
setProject('/A');
await CelerisSample.page();
await host.click({id: 'smpcadd', dataset: {}});
host.input('c.name', 'Beta-galactosidase');
if (input.copies !== null) host.input('c.copies', String(input.copies));
await host.click({dataset: {fetch: 'pdb'}});
console.log(JSON.stringify(submitted));
""", dict(sample=_sample_payload(dict(sm.empty(), pdb=["6CVM"])), copies=copies))
    p = Project(str(tmp_path / "prj"))
    r = sm.fetch(p, pdb="6CVM", get=fixture_get, base=record)
    assert r["sample"]["components"][0]["copies"] == (4 if copies is None else copies)


@pytest.mark.parametrize("late", [False, True], ids=["cached", "late"])
def test_sample_collection_follows_the_current_project(late):
    got = _sample_browser(r"""
let releaseA;
globalThis.api = async url => {
  const root = PROJECT;
  if (!url.includes('collection=')) return input.sample;
  const reply = {collection: {voltage_kv: root === '/A' ? 200 : 300}};
  if (input.late && root === '/A') await new Promise(resolve => {releaseA = resolve;});
  return reply;
};
setProject('/A');
await CelerisSample.page();
const first = host.querySelector('#smpcol').innerHTML;
setProject('/B');
await CelerisSample.page();
if (releaseA) releaseA();
await new Promise(resolve => setImmediate(resolve));
await CelerisSample.page();
console.log(JSON.stringify({first, current: host.querySelector('#smpcol').innerHTML}));
""", dict(sample=_sample_payload(sm.empty()), late=late))
    if not late:
        assert "200 kV" in got["first"]
    assert "300 kV" in got["current"] and "200 kV" not in got["current"]


def test_sample_fetch_enables_save_for_reference_metadata_only(tmp_path):
    p = Project(str(tmp_path / "prj"))
    s = sm.fetch(p, emdb="7770", get=fixture_get)["sample"]
    s["ref_info"]["EMD-7770"]["contour"] = 0.25
    r = sm.fetch(p, emdb="7770", get=fixture_get, base=s)
    got = _sample_browser(r"""
globalThis.api = async url => url.endsWith('/fetch') ? input.fetched : input.sample;
setProject('/A');
await CelerisSample.page();
const before = host.querySelector('#smpsave').disabled;
await host.click({dataset: {fetch: 'emdb'}});
console.log(JSON.stringify({before, after: host.querySelector('#smpsave').disabled}));
""", dict(sample=_sample_payload(s), fetched=r))
    assert got == {"before": True, "after": False}
