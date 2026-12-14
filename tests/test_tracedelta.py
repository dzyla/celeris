# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An edit's trace sent as a change against the page's (tracedelta.py, web/tracedelta.js run with node): after a mutate,
its accept, a deleted residue, an added one, their undo / redo and a refinement, the page's trace changed by the delta -
in Python and in the page's JS - is the whole trace the worker made, list for list; a delta against a trace the worker
no longer keeps (or none) is the whole trace.

    CELERIS_DEVICE=cpu pytest -q tests/test_tracedelta.py
"""
import json
import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import tracedelta as td

from test_modelrefine import APIX, RES, SILENT, frag, synth

JS = os.path.join(os.path.dirname(mz.__file__), "web", "tracedelta.js")
NODE = shutil.which("node")
torch.set_num_threads(2)


def engine(kind):
    m = frag(kind)
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.trace_deltas = True
    return eng


def js_apply(pairs):
    """web/tracedelta.js apply(base, delta) of each pair, then copy (the page's)."""
    src = ("const D = require(process.argv[1]); const P = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           "process.stdout.write(JSON.stringify(P.map(([t, d]) => D.copy(D.apply(t, d)))));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(pairs), capture_output=True, text=True, timeout=120,
                       encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def plain(t):
    return json.loads(json.dumps(t))


@pytest.mark.parametrize("kind", ["protein", "rna"])
def test_the_page_gets_the_whole_trace_from_each_change(kind, tmp_path):
    eng = engine(kind)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    page = eng.trace()                         # (the page's first trace: whole)
    eng.page_has = page["serial"]
    pairs, wants = [], []

    def h(op, **q):
        nonlocal page
        out = mz._handle(None, j, eng, op, q)
        assert not out.get("error"), out
        if "trace" in out:
            page = out["trace"]
        elif "trace_delta" in out:
            d = out["trace_delta"]
            assert d["base"] == page["serial"]
            want = eng._trace_bases[d["set"]["serial"]].t          # the whole trace the worker made
            got = td.apply(page, d)
            assert td.same(got, want)
            assert len(json.dumps(d)) < 0.5 * len(json.dumps(want))
            pairs.append([plain(page), d])
            wants.append(plain(want))
            page = got
        eng.page_has = page["serial"]
        return out

    r = eng.nres // 2
    if kind == "protein":
        steps = [("mutate", dict(residue=r, to="TYR")), ("accept", {}), ("delete_residue", dict(residue=r + 5)),
                 ("add_residue", dict(residue=r + 4, side=1)), ("accept", {}), ("undo", {}), ("undo", {}), ("redo", {}),
                 ("refine", dict(residues=[r], diameter_a=8.0)), ("accept", {}), ("undo", {}), ("redo", {})]
    else:
        steps = [("delete_residue", dict(residue=r)), ("undo", {}), ("redo", {}),
                 ("refine", dict(residues=[r + 2], diameter_a=8.0)), ("accept", {}), ("undo", {})]
    kinds = []
    for op, q in steps:
        if op == "accept" and eng.build_open is None and eng.pending is None and eng.live is None:
            continue
        out = h(op, **q)
        kinds.append("delta" if "trace_delta" in out else "whole" if "trace" in out else "none")
        if op in ("mutate", "add_residue"):
            time.sleep(0.3)
    assert kinds.count("delta") >= 3 and "whole" not in kinds, kinds
    # and to the worker's whole trace of the model as it is now (the problems list's clashes and Q brought up to date)
    d = eng.trace_out()["trace_delta"]
    assert td.same(td.apply(page, d), eng._trace_bases[d["set"]["serial"]].t)
    if NODE is not None:                       # the page's JS gives the same traces
        got = js_apply(pairs)
        assert got == wants


def test_a_change_against_a_trace_not_kept_is_the_whole_trace():
    eng = engine("protein")
    eng.page_has = None
    assert "trace" in eng.trace_out()           # (the page said nothing: whole)
    eng.page_has = 10 ** 6
    assert "trace" in eng.trace_out()           # (a trace the worker never made)
    first = eng.trace()["serial"]
    for _ in range(mz.TRACE_BASES + 2):
        eng.trace()
    eng.page_has = first
    assert "trace" in eng.trace_out()           # (gone from the kept ones)
    s = eng.trace()["serial"]
    eng.page_has = s
    for _ in range(mz.TRACE_BASES + 2):
        eng.trace()                            # (the page's own trace stays kept)
    out = eng.trace_out()
    assert "trace_delta" in out and out["trace_delta"]["base"] == s and not out["trace_delta"]["lists"]
    eng.trace_deltas = False
    assert "trace" in eng.trace_out() and "serial" not in eng.trace_out()["trace"]


def test_lists_without_rows_or_with_nones_and_nested_values():
    """A model above trace_dict's bond limit (no bonds: a ribosome), per-residue lists with None and nested values,
    a list new in the trace (residues.q once the problems list exists): the delta gives the new trace."""
    def trace(n_res, moved=(), q=False):
        res = [k // 3 for k in range(3 * n_res)]
        xyz = [float(k) for k in range(9 * n_res)]
        for a in moved:
            xyz[3 * a] += 0.5
        t = dict(map="", apix=1.0, origin=[0.0, 0.0, 0.0], n_atoms=3 * n_res, xyz=xyz, element=["C"] * (3 * n_res),
                 res=res, ca=[3 * k + 1 for k in range(n_res)], bonds=[],
                 residues=dict(key=[f"A:{k}:ALA" for k in range(n_res)], chain=["A"] * n_res,
                               phi=[None if k == 0 else -60.0 for k in range(n_res)],
                               missing=[[] if k % 2 else ["CB"] for k in range(n_res)]))
        if q:
            t["residues"]["q"] = [0.5] * n_res
        return t

    a = dict(trace(40), serial=1)
    b = dict(trace(40, moved=(7, 30), q=True), serial=2)
    ids = lambda t: [np.asarray([str(r) for r in t["res"]]), np.asarray(["C"] * len(t["res"]))]   # noqa: E731
    d = td.delta(td.Base(a, ids(a)), td.Base(b, ids(b)))
    assert d is not None and td.same(td.apply(a, d), b) and "residues.q" in d["set"]
