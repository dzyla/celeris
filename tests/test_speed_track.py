# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/speed_track.py without a GPU: the rolling-median judge (10 %, 7 runs, per case and GPU model; shared-card runs
left out of the reference; accept restarts it), the record rows from regression_guard rows, the nightly guard's speed
record and its SLOWER problem, regression_guard's shared-card sampler; and three weeks of the cluster's guard timings
replayed: the one documented change of the cases' time (a change of the Refine3D defaults, "1.5-2x" in its commit
message) is flagged on every Refine3D case it slowed, and what else crossed 10 % is pinned."""
import pytest
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import nightly_guard as ng  # noqa: E402
import speed_track as st  # noqa: E402


def test_judge():
    assert st.judge([100.0, 100.0], 150.0)["verdict"] == "no history"
    j = st.judge([100.0, 98.0, 102.0], 111.0)
    assert j["verdict"] == "SLOWER" and j["median"] == 100.0 and j["n"] == 3 and j["ratio"] == 1.11
    assert st.judge([100.0, 98.0, 102.0], 109.0)["verdict"] == "ok"
    assert st.judge([100.0, 98.0, 102.0], 90.0)["verdict"] == "faster"
    assert st.judge([100.0] * 6 + [300.0], 105.0)["verdict"] == "ok"            # one odd night moves no median
    assert st.judge([300.0] * 10 + [100.0] * 7, 105.0)["median"] == 100.0       # the last 7 only
    assert st.judge([100.0] * 5, None)["verdict"] == "FAILED"


def test_history_per_case_and_card_shared_runs_and_reset():
    rows = [dict(case="a", gpu="X", seconds=100.0), dict(case="a", gpu="Y", seconds=50.0),
            dict(case="b", gpu="X", seconds=7.0), dict(case="a", gpu="X", seconds=400.0, shared={"processes": 1}),
            dict(case="a", gpu="X", seconds=None), dict(case="a", gpu="X", seconds=101.0)]
    assert st.history(rows, "a", "X") == [100.0, 101.0]
    rows += [dict(case="a", reset=True), dict(case="a", gpu="X", seconds=150.0)]
    assert st.history(rows, "a", "X") == [150.0] and st.history(rows, "b", "X") == [7.0]
    rows += [dict(case=None, reset=True)]
    assert st.history(rows, "b", "X") == []


def test_add_from_guard_rows_and_cli(tmp_path, capsys):
    rec = str(tmp_path / "speed.jsonl")
    guard = tmp_path / "guard.jsonl"
    rows = [dict(case="a", seconds=s, verdict="ok", commit=f"c{i}", t=f"2026-12-0{i + 1}T02:00:00", gpu="u1",
                 gpu_name="Card") for i, s in enumerate((100.0, 102.0, 98.0))]
    rows += [dict(case="honesty:x", seconds=30.0, verdict="ok"), dict(case="b", verdict="FAILED", gpu="u1", t="2026-12-03T03:00:00")]
    guard.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert st.main(["add", rec, str(guard)]) == 0
    assert st.main(["add", rec, str(guard)]) == 0                            # the same rows again: skipped
    out = st.load(rec)
    assert [r["case"] for r in out] == ["a", "a", "a", "b"]                   # honesty checks are not timed jobs
    assert out[-1]["verdict"] == "FAILED" and out[-1]["seconds"] is None and out[0]["gpu"] == "Card"
    guard.write_text(json.dumps(dict(case="a", seconds=120.0, verdict="ok", gpu="u1", gpu_name="Card",
                                     gpu_shared={"processes": 2, "memory_mib": 9000})) + "\n", encoding="utf-8")
    assert st.main(["add", rec, str(guard)]) == 1                            # 120 / 100: flagged, exit 1
    last = st.load(rec)[-1]
    assert last["verdict"] == "SLOWER" and last["ratio"] == 1.2 and last["shared"]["processes"] == 2
    assert "shared with other processes" in st.problem(last)
    assert st.history(st.load(rec), "a", "Card") == [100.0, 102.0, 98.0]     # the shared run is no reference
    assert st.main(["accept", rec, "a", "--note", "deliberate"]) == 0
    assert st.history(st.load(rec), "a", "Card") == []
    assert st.main(["show", rec]) == 0 and "SLOWER" in capsys.readouterr().out


STUB = '''
import json, os, sys
cfg = json.load(open(sys.argv[2]))
val = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "values.json")))
with open(cfg["results"], "a") as fo:
    for c in cfg["cases"]:
        fo.write(json.dumps({"case": c["name"], c["metric"]: 0.6, "verdict": "ok", "seconds": val[c["name"]],
                             "gpu": "u1", "gpu_name": "Card", "commit": "unknown"}) + "\\n")
'''


def _root(tmp_path):
    import hashlib
    root = tmp_path / "nightly"
    (root / "code" / "scripts").mkdir(parents=True)
    (root / "code" / "scripts" / "regression_guard.py").write_text(STUB, encoding="utf-8")
    (root / "code" / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (root / ".env_pyproject").write_text(hashlib.sha256((root / "code" / "pyproject.toml").read_bytes()).hexdigest(), encoding="utf-8")
    (tmp_path / "p").mkdir()
    cases = [dict(name=n, project=str(tmp_path / "p"), type="Refine3D", model="m.cif", bands=["3.5,3.0"],
                  baseline=0.6, tolerance=0.004) for n in ("a", "b")]
    (root / "guard.json").write_text(json.dumps(dict(results=str(root / "guard.jsonl"), cases=cases)), encoding="utf-8")
    return root


def _night(root, a, b, *extra):
    (root / "code" / "values.json").write_text(json.dumps(dict(a=a, b=b)), encoding="utf-8")
    rc = ng.main([str(root), "--python", sys.executable, "--no-fetch", *extra])
    nights = sorted(os.listdir(os.path.join(root, "nights")), key=lambda n: (n[:10], int(n[11:] or 0)))
    return rc, json.load(open(os.path.join(root, "nights", nights[-1], "summary.json"), encoding="utf-8"))


@pytest.mark.skipif(os.name == "nt", reason="the nightly guard runs on Linux (flock)")
def test_nightly_guard_flags_a_slower_case(tmp_path, monkeypatch):
    monkeypatch.setattr(ng.shutil, "which", lambda name: None)                # no gh
    root = _root(tmp_path)
    for s in (100.0, 104.0, 97.0):
        rc, summ = _night(root, 50.0, s)
        assert rc == 0 and summ["status"] == "ok"
    rc, summ = _night(root, 51.0, 125.0, "--dry-run")                         # a dry run: not in the record
    assert rc == 0 and len(st.load(str(root / "speed.jsonl"))) == 6
    rc, summ = _night(root, 51.0, 125.0)
    assert rc == 1 and summ["status"] == "SLOWER"
    assert [p["case"] for p in summ["problems"]] == ["b"]
    assert "rolling median 100.0 s of its last 3 runs on Card (+25 %" in summ["problems"][0]["problem"]
    night = os.path.join(root, "nights", summ["night"])
    assert "slower" in open(os.path.join(night, "issue_b.md"), encoding="utf-8").read()
    assert "median 100.0, SLOWER" in open(os.path.join(root, "STATUS.txt"), encoding="utf-8").read()
    rec = st.load(str(root / "speed.jsonl"))
    assert len(rec) == 8 and rec[-1]["verdict"] == "SLOWER" and rec[-1]["gpu"] == "Card"
    assert st.main(["accept", str(root / "speed.jsonl"), "b"]) == 0              # the slower time was deliberate
    rc, summ = _night(root, 50.0, 126.0)
    assert rc == 0 and summ["status"] == "ok"
    # a night whose fetch fails (code/ is no git clone here) runs no guard: the cumulative file's old rows are not
    # that night's, and none reach the speed record
    n = len(st.load(str(root / "speed.jsonl")))
    rc = ng.main([str(root), "--python", sys.executable])
    assert rc == 2 and len(st.load(str(root / "speed.jsonl"))) == n


def test_shared_gpu_sampler(monkeypatch):
    import subprocess
    import regression_guard as rg

    class R:
        stdout = (f"{os.getpid()}, GPU-aaa, 5000\n111, GPU-aaa, 2000\n222, GPU-aaa, 3000\n333, GPU-bbb, 9000\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    s = rg.SharedGpu("aaa", every=3600)
    assert s.result() == {"processes": 2, "memory_mib": 5000}
    R.stdout = f"{os.getpid()}, GPU-aaa, 5000\n"
    assert rg.SharedGpu("GPU-aaa", every=3600).result() is None
    assert rg.SharedGpu(None).result() is None


# The cluster's nightly guard (exclusive RTX A5000 cards, three weeks), seconds per case and run (keys: the runs' code
# ids). 6662972c -> eccbaf8c spans a change of the Refine3D defaults (its message: "regression guard +0.013 to +0.019
# on all five Refine3D cases. 1.5-2x" the time); hcn1_localrefine did not change. 66f37ea0 -> 7b86d1e2: an earlier
# change before any history.
CLUSTER = [("66f37ea0", 73.2, 90.9, 157.7, 152.0, 216.8, 297.4), ("7b86d1e2", 65.3, 96.4, 225.7, 136.3, 412.6, 400.8),
           ("9c66aa01", 68.9, 98.2, 229.1, 144.8, 407.5, 395.6), ("dbcfe953", 75.2, 98.9, 226.4, 148.4, 414.6, 418.7),
           ("371e717e", 56.6, 96.7, 224.9, 147.1, 410.3, 412.6), ("c5239af2", 60.8, 102.3, 225.3, 143.6, 413.2, 405.6),
           ("bf0658eb", 80.0, 105.3, 229.0, 153.3, 419.4, 414.6), ("f073e3fb", 73.5, 104.4, 224.3, 136.5, 415.6, 413.3),
           ("1cbf2470", 75.8, 109.3, 230.2, 142.7, 425.8, 392.0), ("482a2262", 67.1, 104.4, 227.7, 137.2, 410.0, 377.0),
           ("17ca3643", 61.8, 107.1, 219.7, 139.0, 416.4, 378.9), ("0e8aa841", 64.0, 109.4, 229.1, 140.3, 415.3, 381.8),
           ("1dd9c9fb", 70.1, 110.7, 231.6, 143.4, 416.5, 373.8), ("6662972c", 74.5, 112.2, 231.9, 151.4, 423.8, 379.4),
           ("eccbaf8c", 101.1, 202.0, 456.6, 141.8, 739.7, 550.8), ("0102ca04", 107.1, 208.8, 464.7, 144.1, 753.4, 555.4)]
CASES = ("bgal_refine3d", "t20s_refine3d", "hcn1_refine3d", "hcn1_localrefine", "cb1_refine3d", "inx6_refine3d")


def test_cluster_history_replayed(tmp_path):
    rec = str(tmp_path / "speed.jsonl")
    for c, *sec in CLUSTER:
        st.add(rec, [dict(commit=c, case=k, seconds=s, gpu=None) for k, s in zip(CASES, sec)], "replay")
    slow = {(r["commit"], r["case"]) for r in st.load(rec) if r["verdict"] == "SLOWER"}
    assert {k for c, k in slow if c == "eccbaf8c"} == set(CASES) - {"hcn1_localrefine"}
    assert {k for c, k in slow if c == "0102ca04"} == set(CASES) - {"hcn1_localrefine"}   # until accepted
    # otherwise: t20s after a week of commits (1cbf2470: 109.3 s against a median of 98.9 s - the case crept from 91 s
    # to 112 s over these weeks) and the shortest case (bgal, about a minute, most of it reading the set: +-15 % on a
    # quiet card) twice
    assert {(c, k) for c, k in slow if c not in ("eccbaf8c", "0102ca04")} == {
        ("bf0658eb", "bgal_refine3d"), ("1cbf2470", "bgal_refine3d"), ("1cbf2470", "t20s_refine3d")}
