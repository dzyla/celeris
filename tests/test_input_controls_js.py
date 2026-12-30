# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Input counts, automatic sources and list edits used by the dashboard (Node, no browser needed)."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

JS = Path(__file__).resolve().parents[1] / "celeris" / "web" / "inputs.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
HANG_S = 300.0     # a hang guard: node returns as soon as the script ends (slow 4-core runners)


def run(body):
    src = """
const fs = require('fs'), vm = require('vm');
const elements = {}, events = [];
const context = vm.createContext({
  $: id => elements[id] || null, esc: s => String(s ?? ''), jobs: [], types: {},
  icon: () => '', withProject: s => s, v3frame: () => 'particle', Event: class {constructor(type) {this.type = type;}},
  elements, events,
});
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
const result = vm.runInContext(process.argv[2], context);
process.stdout.write(JSON.stringify(result));
"""
    r = subprocess.run([NODE, "-e", src, str(JS), body], capture_output=True, text=True, timeout=HANG_S, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_counts_and_inherited_alignments():
    states = run("""(() => {
      const particles = {name:'particles', kind:'particles', min_count:1, max_count:null, join:true};
      const mask = {name:'mask', kind:'mask', min_count:1, max_count:1};
      const poses = {name:'poses', kind:'poses', min_count:1, max_count:1, auto_from_particles:true};
      const t = {inputs:[particles, mask, poses]};
      elements['#in_particles'] = {value:'12, 15'};
      elements['#in_mask'] = {value:''};
      elements['#in_poses'] = {value:''};
      const first = t.inputs.map(i => connectionState(t, i));
      elements['#in_mask'].value = '12,15';
      const tooMany = connectionState(t, mask);
      elements['#in_particles'].value = '12, 012';
      return {first, tooMany, repeated:connectionState(t, particles)};
    })()""")
    assert states["first"][0]["text"] == "2 chosen" and not states["first"][0]["error"]
    assert states["first"][1]["error"] == "Choose the mask."
    assert states["first"][2]["text"] == "From particles" and not states["first"][2]["error"]
    assert states["tooMany"]["error"] == "Only one mask can be used here."
    assert "twice" in states["repeated"]["error"]


def test_file_alternatives_and_reference_minimum():
    out = run("""(() => {
      const map = {name:'reference', kind:'map', min_count:1, max_count:1};
      const refs = {name:'references', many:true, kind:'map', min_count:2, max_count:null, allow_repeats:true};
      const t = {inputs:[map, refs]};
      elements['#in_reference'] = {value:''};
      elements['#f_reference_path'] = {value:'/maps/reference.mrc'};
      elements['#in_references'] = {value:'12'};
      const missing = connectionState(t, refs);
      elements['#in_references'].value = '12, 12';
      return {map:connectionState(t, map), missing, repeats:connectionState(t, refs)};
    })()""")
    assert not out["map"]["error"] and out["map"]["text"] == "Using reference path"
    assert out["missing"]["error"] == "Choose at least two maps (1 so far)."
    assert not out["repeats"]["error"]


def test_list_edits_emit_change_and_specials_do_not_load_snapshots():
    out = run("""(() => {
      const inp = {name:'references', kind:'map', many:true, special:['decoy','lattice'], allow_repeats:true};
      const tray = {innerHTML:'', querySelectorAll:() => []};
      elements['#tray_references'] = tray;
      elements['#in_references'] = {value:'', dispatchEvent:e => events.push(e.type)};
      setMany({inputs:[inp]}, inp, ['lattice','12','decoy']);
      return {value:elements['#in_references'].value, events, html:tray.innerHTML};
    })()""")
    assert out["value"] == "12, lattice, decoy" and out["events"] == ["change"]
    assert "ref=lattice" not in out["html"] and "ref=decoy" not in out["html"]
    assert "job NaN" not in out["html"]


def test_count_text_in_words():
    out = run("""[
      countText({kind:'map', min_count:1, max_count:1}),
      countText({kind:'mask', min_count:0, max_count:1}),
      countText({kind:'map', many:true, min_count:2, max_count:null, allow_repeats:true}),
      countText({kind:'particles', join:true, min_count:1, max_count:null}),
    ]""")
    assert out == ["", "optional", "two or more maps (a map may come more than once)",
                   "one or more particle sets (several are joined)"]


def test_join_why_each_ignores_box_and_pixel_size():
    """One job per class (jobeach.py) makes no join: cards of another box or pixel size are not greyed then; a card
    that is not finished or a 2D classification still is. eachValue reads the joined input's switch."""
    out = run("""(() => {
      const base = {id:40, status:'finished', holds:['images', 'poses'], box:256, apix:1.06};
      const other = {id:52, status:'finished', holds:['images', 'poses'], box:300, apix:0.83};
      const running = {id:60, status:'running', holds:['images', 'poses'], box:256, apix:1.06};
      const particles = {name:'particles', kind:'particles', join:true};
      elements['#in_particles'] = {value:'40, 52', dataset:{each:'1'}};
      const on = eachValue({inputs:[particles]});
      elements['#in_particles'].dataset.each = '0';
      return {join:joinWhy(other, base), each:joinWhy(other, base, true), running:joinWhy(running, base, true),
              on, off:eachValue({inputs:[particles]})};
    })()""")
    assert out["join"].startswith("box 300 px, not 256 px as 040")
    assert out["each"] == "" and out["running"].startswith("not finished")
    assert out["on"] is True and out["off"] is False
