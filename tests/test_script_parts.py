# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Page scripts that are several files (celeris.webfiles.SPLIT_JS; the 3D map viewer has tests/test_volume_parts.py):
the script's last file keeps its name and describes the others. The files share one object while they load
(window.Celeris...Parts, removed by the last file) and the parts of one view / scene / page share another (`view`,
`scene`, `page`): a file or part takes names in its first lines (const {...} = X), gives them in its last
(Object.assign(X, {...}); a variable that is set later as a getter / setter: Object.defineProperties) and writes a
later part's name X.name. A name taken that no earlier part gives, or an X.name nobody gives, would be undefined
without any error until it is used. Checked here: every page lists all the files, together and in order; each name
taken is given by an earlier file / part and each X.name by some part, nothing twice; loaded in node, each file takes
only what an earlier one gave, only the last file makes the script's global, with the same keys as before the split,
and the shared object is gone afterwards."""
import json
import os
import re
import shutil
import subprocess

import pytest

from celeris import webfiles

import jsparts
import volumejs

WEB = webfiles.WEB
# script -> the object its files share while they load, its name in the files (`xp`), the object the parts of a view
# share (`view`), the global the script makes (`made`) with its keys, and - `whole` - a script whose every line is in
# a part: the files but the last hold one function each (window.<shared>.<part>), which the last file runs in order
SCRIPTS = {
    "modelview.js": dict(shared="CelerisModelViewParts", xp="MP", view="view", made="CelerisModelView", whole=False,
                         keys="CHAIN ELEM RAMP RANGE attach compSource prewarm surfaceAtomKeep traceSource warmSources"),
    "studioscene.js": dict(shared="CelerisStudioSceneParts", xp="SSP", view="scene", made="CelerisStudioScene", whole=False,
                           keys="BOND CHAIN PRESET_ALIASES RAMPS SCHEMES SEQ STUDIO_MODES create drawLegend effective filterText "
                                "histOf levelValue modeOf numRange planesOf pngDpi pngText presetKey presets rampColour rmsOf scheme "
                                "seqColours within zoneStep"),
    "studio.js": dict(shared="CelerisStudioParts", xp="PARTS", view="page", made="celerisStudio", whole=True,
                      keys="add apply busy change command draw drawn exportPng exportTab lastExport movie redo scene select "
                           "selected selection spec undo"),
}
NAMES = sorted(SCRIPTS)


def _src(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as fh:
        return fh.read()


def test_every_split_script_is_checked():
    assert set(SCRIPTS) | {"volume.js"} == set(webfiles.SPLIT_JS)
    for name, files in webfiles.SPLIT_JS.items():
        assert files[-1] == name and len(set(files)) == len(files)
    every = [f for files in webfiles.SPLIT_JS.values() for f in files]
    assert len(set(every)) == len(every)                  # (a file is part of one script)


@pytest.mark.parametrize("name", NAMES)
def test_the_files_exist_and_the_last_lists_them(name):
    files = webfiles.script_files(name)
    head = _src(name).split("(function () {")[0]
    for n in files:
        assert os.path.isfile(os.path.join(WEB, n)), n
        assert re.search(r"^//   " + re.escape(n) + r"\s", head, re.M), n   # (the list a reader finds is this one)


@pytest.mark.parametrize("name", NAMES)
def test_every_page_lists_all_the_files_in_order(name):
    files = webfiles.script_files(name)
    seen = 0
    for page in sorted(p for p in os.listdir(WEB) if p.endswith(".html")):
        scripts = re.findall(r'<script src="/web/([A-Za-z0-9_.-]+\.js)"', _src(page))
        mine = [s for s in scripts if s in files]
        if not mine:
            continue
        seen += 1
        i = scripts.index(files[0])
        assert tuple(scripts[i:i + len(files)]) == files, (page, scripts[i:i + len(files)])   # (all, in order, together)
        assert len(mine) == len(files), page
    assert seen >= 1


def _names(text):
    return [n.strip().split(":")[0].strip() for n in text.split(",") if n.strip()]


def _unit(text, obj, ind):
    """(names taken, names given, names used as obj.name) of one file's / part's text at the indentation `ind`."""
    o = re.escape(obj)
    takes = [x for m in re.finditer(rf"^{ind}const \{{([^}}]*)\}} = {o};", text, re.M) for x in _names(m.group(1))]
    gives = [x for m in re.finditer(rf"^{ind}Object\.assign\({o}, \{{([^}}]*)\}}\);", text, re.M) for x in _names(m.group(1))]
    for m in re.finditer(rf"^{ind}Object\.defineProperties\({o}, \{{\n(.*?)^{ind}\}}\);", text, re.M | re.S):
        for a, b, c in re.findall(r"(\w+): \{get: \(\) => (\w+), set: v_ => \{ (\w+) = v_; \}\}", m.group(1)):
            assert a == b == c, (a, b, c)                 # (a getter / setter of the variable of that name)
            gives.append(a)
        assert m.group(1).count("{get:") == len(re.findall(r"\}\},", m.group(1)))
    code = "\n".join(ln.split("//")[0] for ln in text.split("\n"))
    return takes, gives, set(re.findall(rf"(?<![\w$.]){o}\.([A-Za-z_$][\w$]*)", code))


def _check(units, obj, ind, also=()):
    """units: [(label, text)] in running order. Each name taken is given earlier, none twice, each obj.name given."""
    given, got = set(), []
    for label, text in units:
        takes, gives, used = _unit(text, obj, ind)
        missing = [x for x in takes if x not in given]
        assert not missing, (label, obj, missing)
        assert len(set(takes)) == len(takes), label
        twice = [x for x in gives if x in given or gives.count(x) > 1]
        assert not twice, (label, obj, twice)
        given |= set(gives)
        got.append((label, used))
    for label, used in got:
        assert used <= given | set(also), (label, obj, sorted(used - given - set(also)))
    return given


@pytest.mark.parametrize("name", NAMES)
def test_each_name_taken_is_given_by_an_earlier_part(name):
    k, files = SCRIPTS[name], webfiles.script_files(name)
    main, view = _src(name), k["view"]
    if k["whole"]:
        # each file but the last: window.<shared>.<part> = function (page) {...}; the last runs them in file order
        made = []
        for n in files[:-1]:
            m = re.findall(rf"^window\.{k['shared']}\.(\w+) = function \({view}\) \{{$", _src(n), re.M)
            assert len(m) == 1, n
            made.append(m[0])
        calls = list(re.finditer(rf"\b{k['xp']}\.(\w+)\({view}\);", main))
        assert [c.group(1) for c in calls] == made, (made, [c.group(1) for c in calls])
        assert f"delete window.{k['shared']};" in main[:calls[0].start()]     # (before any part runs)
        units = [("head", main[:calls[0].start()])] + [(n, _src(n)) for n in files[:-1]] + [("tail", main[calls[-1].end():])]
        given = _check(units, view, "  ")
        assert given, name
        # nothing is declared at the page's top level by two parts
        seen = {}
        for label, text in units:
            for d in re.findall(r"^  (?:async )?function (\w+)\(", text, re.M):
                assert d not in seen, (d, seen[d], label)
                seen[d] = label
        return
    xp = k["xp"]
    assert main.rstrip().endswith(f"delete window.{k['shared']};\n}})();")
    _check([(n, _src(n)) for n in files], xp, "  ")
    # the parts of a view: the last file's function calls them in one line, in the order of the files
    calls = re.search(rf"^    ((?:{xp}\.\w+\({view}\); ?)+)$", main, re.M)
    assert calls, "the parts of a view are called in one line"
    called = re.findall(rf"{xp}\.(\w+)\({view}\)", calls.group(1))
    part_files, made = [], []
    for n in files[:-1]:
        m = re.search(rf"^  function (\w+)\({view}\) \{{$", _src(n), re.M)
        if m:
            part_files.append(n)
            made.append(m.group(1))
    assert called == made and made, (called, made)
    units = [("head", main[:calls.start()])] + [(n, _src(n)) for n in part_files] + [("tail", main[calls.end():])]
    _check(units, view, "    ")
    seen = {}
    for n in files:                                       # nothing is declared at the script's top level by two files
        for d in re.findall(r"^  (?:async )?function (\w+)\(|^  const ([A-Z][A-Z0-9_]+) = ", _src(n), re.M):
            d = d[0] or d[1]
            if d == xp:
                continue
            assert d not in seen, (d, seen[d], n)
            seen[d] = n


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("name", [n for n in NAMES if not SCRIPTS[n]["whole"]])
def test_each_file_takes_only_what_an_earlier_one_gave(name):
    k = SCRIPTS[name]
    js = r"""
    const [shared, made, vol, geom, ...files] = process.argv.slice(1);
    let parts; const window = global.window = {};
    require(vol); window.CelerisModelGeom = require(geom);
    Object.defineProperty(window, shared, {configurable: true, get: () => parts,
      set: v => { parts = new Proxy(v, {get(t, k) { if (typeof k === 'string' && !(k in t)) throw new Error('not given yet: ' + k); return t[k]; }}); }});
    const out = {loaded: []};
    for (const f of files) { require(f); out.loaded.push(made in window); }
    out.left = shared in window; out.keys = Object.keys(window[made]).sort();
    process.stdout.write(JSON.stringify(out));"""
    p = subprocess.run(["node", "-e", js, k["shared"], k["made"], volumejs.bundle(), os.path.join(WEB, "modelgeom.js"), *jsparts.paths(name)],
                       capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["left"] is False
    assert not any(out["loaded"][:-1]) and out["loaded"][-1]          # (only the last file makes the script's global)
    assert out["keys"] == sorted(k["keys"].split())                   # (the script's public names, as before the split)


@pytest.mark.parametrize("name", [n for n in NAMES if SCRIPTS[n]["whole"]])
def test_a_whole_page_script_makes_its_global_in_the_last_file(name):
    k, files = SCRIPTS[name], webfiles.script_files(name)
    for n in files[:-1]:
        assert f"window.{k['made']} =" not in _src(n), n
    m = re.search(rf"^  window\.{k['made']} = \{{(.*?)\}};$", _src(name), re.M | re.S)
    assert m
    for key in k["keys"].split():
        assert re.search(rf"\b{key}\b", m.group(1)), key
