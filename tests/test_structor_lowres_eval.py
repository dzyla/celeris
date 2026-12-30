# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/structor_lowres_eval.py compare: per-band pooled numbers, paired differences, failed maps counted as zero."""
import importlib.util
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _row(e, k):
    n = np.full(6, 100)
    return dict(emdb=e, trace=dict(bands=[[100, 0, int(100 * k), int(50 * k), 0, 0] for _ in range(6)],
                                   pred_bands=[[100, int(80 * k)] for _ in range(6)],
                                   seq_bands=[[100, int(60 * k)] for _ in range(6)]))


def test_compare_pools_pairs_and_zero_fills_failures(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("lre", os.path.join(ROOT, "scripts", "structor_lowres_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ents = [dict(emdb=f"EMD-{i}", res=5.0 + i / 2) for i in range(6)]
    json.dump(dict(test=ents), open(tmp_path / "list.json", "w"))
    for name, k in (("a", 0.5), ("b", 0.8)):
        d = tmp_path / name
        d.mkdir()
        rows = [_row(e["emdb"], k) for e in (ents[:-1] if name == "a" else ents)]   # run a fails on the last map: zero
        json.dump(rows, open(d / "rows.json", "w"))
    m.compare([f"{tmp_path}/a:shipped", f"{tmp_path}/b:armA", "--list", str(tmp_path / "list.json"),
               "--draws", "50", "--out", str(tmp_path / "o.json")])
    o = json.load(open(tmp_path / "o.json"))
    allb = o["all | all bands"]
    assert o["failures"]["shipped"] == ["EMD-5"] and o["failures"]["armA"] == []
    assert abs(allb["shipped"]["recall"] - 5 * 0.5 / 6) < 1e-3          # the failed map: zero hits, deposited residues counted only if a run has them
    assert abs(allb["armA"]["recall"] - 0.8) < 1e-3
    assert allb["armA minus shipped"]["recall"]["diff"] > 0.2
    assert allb["armA minus shipped"]["recall"]["ci"][0] > 0
    assert "map 5.5-6.5 | 5-6" in o


def _mod():
    spec = importlib.util.spec_from_file_location("lre", os.path.join(ROOT, "scripts", "structor_lowres_eval.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_compare_counts_a_row_without_a_trace_as_a_failed_map(tmp_path):
    """A map whose row holds no trace (a build that stopped) is a failure like a missing row: zero hits against the
    deposited residues another run reports, not a map left out of that run's denominator."""
    m = _mod()
    ents = [dict(emdb=f"EMD-{i}", res=5.0 + i / 2) for i in range(6)]
    json.dump(dict(test=ents), open(tmp_path / "list.json", "w"))
    for name, k in (("a", 0.5), ("b", 0.8)):
        (tmp_path / name).mkdir()
        rows = [_row(e["emdb"], k) for e in ents]
        if name == "a":
            rows[-1] = dict(emdb="EMD-5", error="stopped")
        json.dump(rows, open(tmp_path / name / "rows.json", "w"))
    m.compare([f"{tmp_path}/a:shipped", f"{tmp_path}/b:armA", "--list", str(tmp_path / "list.json"),
               "--draws", "20", "--out", str(tmp_path / "o.json")])
    o = json.load(open(tmp_path / "o.json"))
    assert o["failures"]["shipped"] == ["EMD-5"]
    assert abs(o["all | all bands"]["shipped"]["recall"] - 5 * 0.5 / 6) < 1e-3


def test_compare_draws_every_map_of_a_selection_equally_often(tmp_path):
    """The paired interval of a map-resolution bin draws its maps uniformly, also when the bin's size does not divide
    the list's (14 validation maps, bins of 5 / 4 / 5): one map differs from the baseline, the others are equal, so the
    share of draws with a positive difference is 1 - (1 - 1/k)^k whichever map it is."""
    m = _mod()
    res = [4.6, 4.7, 4.8, 4.9, 5.0, 5.6, 5.7, 5.8, 5.9, 6.6, 6.7, 6.8, 6.9, 7.0]
    ents = [dict(emdb=f"EMD-{i}", res=r) for i, r in enumerate(res)]
    json.dump(dict(val=ents), open(tmp_path / "list.json", "w"))
    means = []
    for odd in (5, 8):                                    # the first and the last map of the 5.5-6.5 bin (4 maps)
        for name in ("a", "b"):
            d = tmp_path / f"{name}{odd}"
            d.mkdir()
            json.dump([_row(e["emdb"], 0.9 if (name == "b" and i == odd) else 0.5) for i, e in enumerate(ents)],
                      open(d / "rows.json", "w"))
        out = tmp_path / f"o{odd}.json"
        m.compare([f"{tmp_path}/a{odd}:base", f"{tmp_path}/b{odd}:arm", "--list", str(tmp_path / "list.json"), "--key", "val",
                   "--draws", "4000", "--out", str(out)])
        means.append(json.load(open(out))["map 5.5-6.5 | all bands"]["arm minus base"]["recall"]["diff"])
    assert abs(means[0] - 0.1) < 0.006 and abs(means[1] - 0.1) < 0.006, means      # 0.4 x 1/4 of the draws, both maps
