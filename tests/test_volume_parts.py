# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The 3D map viewer is one script in several files (celeris.webfiles.VOLUME_JS; web/volume.js, the last, describes
them). The files share window.CelerisVolumeParts while they load and a view's parts share one object, `view`: a name
a file or part takes that no earlier one gives would be undefined without any error until it is used. Checked here:
every page lists all the files in order; loaded in node, each file takes only names an earlier file gave and the
shared object is gone afterwards; each part of a view takes only what an earlier part gives, and every `view.name`
written out is given or set by some part."""
import json
import os
import re
import shutil
import subprocess

import pytest

from celeris import webfiles

WEB = webfiles.WEB
PARTS = webfiles.VOLUME_JS


def _src(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as fh:
        return fh.read()


def test_the_files_exist_and_volume_js_is_last():
    assert PARTS[-1] == "volume.js" and len(set(PARTS)) == len(PARTS)
    for n in PARTS:
        assert os.path.isfile(os.path.join(WEB, n)), n
    head = _src("volume.js").split("(function () {")[0]
    for n in PARTS:                                       # (the list a reader finds in volume.js is this one)
        assert re.search(r"^//   " + re.escape(n) + r"\s", head, re.M), n


def test_every_page_lists_all_the_files_in_order():
    pages = [p for p in sorted(os.listdir(WEB)) if p.endswith(".html")]
    seen = 0
    for page in pages:
        scripts = re.findall(r'<script src="/web/([A-Za-z0-9_.-]+\.js)"', _src(page))
        mine = [s for s in scripts if s in PARTS]
        if not mine:
            continue
        seen += 1
        i = scripts.index(PARTS[0])
        assert tuple(scripts[i:i + len(PARTS)]) == PARTS, (page, scripts[i:i + len(PARTS)])    # (all, in order, together)
        assert len(mine) == len(PARTS), page
    assert seen >= 4                                      # project, studio, view, placemol


def test_studiocmd_loads_the_same_files_in_node():
    """studiocmd.js without a page (node: its tests) loads the viewer itself: its own copy of the list."""
    s = _src("studiocmd.js")
    m = re.search(r"const files = \[([^\]]*)\];", s[s.index("const volume = () => {"):])
    assert tuple(re.findall(r"'([a-z]+\.js)'", m.group(1))) == PARTS


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_each_file_takes_only_what_an_earlier_one_gave():
    js = r"""
    let parts; const window = global.window = {};
    Object.defineProperty(window, 'CelerisVolumeParts', {configurable: true, get: () => parts,
      set: v => { parts = new Proxy(v, {get(t, k) { if (typeof k === 'string' && !(k in t)) throw new Error('not given yet: ' + k); return t[k]; }}); }});
    const out = {loaded: []};
    for (const f of process.argv.slice(1)) { require(f); out.loaded.push(Object.keys(window)); }
    out.left = 'CelerisVolumeParts' in window; out.create = typeof window.CelerisVolume.create; out.keys = Object.keys(window.CelerisVolume).length;
    process.stdout.write(JSON.stringify(out));"""
    p = subprocess.run(["node", "-e", js, *(os.path.join(WEB, n) for n in PARTS)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["left"] is False and out["create"] == "function" and out["keys"] > 50
    assert all("CelerisVolume" not in k for k in out["loaded"][:-1]) and "CelerisVolume" in out["loaded"][-1]   # (only the last file makes it)


def _names(text):
    return [n.strip().split(":")[0].strip() for n in text.split(",") if n.strip()]


def test_each_part_of_a_view_takes_only_what_an_earlier_part_gives():
    order = ["volume.js"] + [n for n in PARTS if n.startswith("volview")]        # create() itself, then the parts it calls
    calls = re.search(r"^    ((?:VP\.view\w+\(view\); ?)+)$", _src("volume.js"), re.M)
    assert calls, "create() calls the view's parts in one line"
    called = re.findall(r"VP\.(view\w+)\(view\)", calls.group(1))
    made = [re.search(r"^  function (view\w+)\(view\) \{$", _src(n), re.M).group(1) for n in order[1:]]
    assert called == made, (called, made)                 # (called in the order of the files)
    given, set_, takes, used = {"canvas", "opts"}, set(), {}, {}
    gives = {}
    for n in order:
        s = _src(n)
        takes[n] = [x for m in re.finditer(r"const \{([^}]*)\} = view;", s) for x in _names(m.group(1))]
        gives[n] = [x for m in re.finditer(r"Object\.assign\(view, \{([^}]*)\}\);", s) for x in _names(m.group(1))]
        code = "\n".join(ln.split("//")[0] for ln in s.split("\n"))
        used[n] = set(re.findall(r"\bview\.([A-Za-z_]\w*)", code))
        set_ |= set(re.findall(r"\bview\.([A-Za-z_]\w*) ?=(?!=)", code))
    assert takes["volume.js"] == ["api"]                  # (create() takes the finished view's methods back)
    for n in order[1:]:
        missing = [x for x in takes[n] if x not in given | set(gives["volume.js"])]
        assert not missing, (n, missing)
        assert len(set(takes[n])) == len(takes[n]), n
        given |= set(gives[n])
    every = given | set(gives["volume.js"]) | set_
    for n in order:
        assert used[n] <= every, (n, sorted(used[n] - every))
