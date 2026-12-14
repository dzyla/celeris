# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/nightly_guard.py without a GPU or GitHub: a stub regression guard in a fake checkout; the night's folder,
the comparison with the baselines and with the previous night, the dry run's issue texts, FAILED when gh is absent,
a crash of the guard's process reported as FAILED."""
import pytest
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import nightly_guard as ng  # noqa: E402

STUB = '''
import json, os, sys
cfg = json.load(open(sys.argv[2]))
val = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "values.json")))
if val.get("crash"):
    raise SystemExit(3)
worst = 0
with open(cfg["results"], "a") as fo:
    for c in cfg["cases"]:
        if not os.path.isdir(c["project"]):
            fo.write(json.dumps(dict(case=c["name"], verdict="FAILED", error="missing project")) + "\\n"); worst = 2
            continue
        v = val[c["name"]]; d = v - c["baseline"]
        verdict = "REGRESSION" if d < -0.004 else "better" if d > 0.004 else "ok"
        worst = max(worst, 1 if verdict == "REGRESSION" else 0)
        fo.write(json.dumps({"case": c["name"], c["metric"]: v, "verdict": verdict, "seconds": 1.0}) + "\\n")
    for n, v in val.get("honesty", {}).items():
        fo.write(json.dumps({"case": "honesty:" + n, "verdict": v, "seconds": 1.0}) + "\\n")
        worst = max(worst, {"ok": 0, "HONESTY FAILED": 1}.get(v, 2))
sys.exit(worst)
'''


def _root(tmp_path, values):
    root = tmp_path / "nightly"
    (root / "code" / "scripts").mkdir(parents=True)
    (root / "code" / "scripts" / "regression_guard.py").write_text(STUB, encoding="utf-8")
    (root / "code" / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (root / ".env_pyproject").write_text(hashlib.sha256((root / "code" / "pyproject.toml").read_bytes()).hexdigest(), encoding="utf-8")
    (root / "code" / "values.json").write_text(json.dumps(values), encoding="utf-8")
    (tmp_path / "p").mkdir()
    cases = [dict(name=n, project=str(tmp_path / "p"), type="Refine3D", model="m.cif", bands=["3.5,3.0"],
                  baseline=0.6, tolerance=0.004) for n in ("a", "b")]
    (root / "guard.json").write_text(json.dumps(dict(results=str(root / "guard.jsonl"), cases=cases)), encoding="utf-8")
    return root


def _run(root, *extra):
    return ng.main([str(root), "--python", sys.executable, "--no-fetch", *extra])


def _summaries(root):
    return [json.load(open(os.path.join(root, "nights", d, "summary.json"), encoding="utf-8"))
            for d in sorted(os.listdir(os.path.join(root, "nights")))]


@pytest.mark.skipif(os.name == "nt", reason="the nightly guard runs on Linux (flock)")
def test_ok_then_regression_and_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(ng.shutil, "which", lambda name: None)    # no gh
    root = _root(tmp_path, dict(a=0.601, b=0.600))
    assert _run(root) == 0
    s = _summaries(root)[-1]
    assert s["status"] == "ok" and not s["problems"] and not os.path.exists(os.path.join(root, "nights", s["night"], "FAILED"))
    # b regresses against its baseline; a drops 0.003 from the previous night (within tolerance: fine)
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.598, b=0.590)), encoding="utf-8")
    assert _run(root) == 1
    s = _summaries(root)[-1]
    night = os.path.join(root, "nights", s["night"])
    assert [p["case"] for p in s["problems"]] == ["b"] and s["status"] == "REGRESSION"
    t = {e["case"]: e for e in s["table"]}
    assert t["b"]["delta_baseline"] == -0.01 and t["b"]["previous"] == 0.6 and t["a"]["delta_previous"] == -0.003
    assert str(root) not in open(os.path.join(night, "issue_b.md"), encoding="utf-8").read()
    assert os.path.exists(os.path.join(night, "issue_b.md")) and "gh is not logged in" in open(os.path.join(night, "FAILED"), encoding="utf-8").read()
    # b: 0.005 below the previous night (and below its baseline); a: 0.0005 below, fine
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.5975, b=0.585)), encoding="utf-8")
    assert _run(root, "--dry-run") == 1
    s = _summaries(root)[-1]
    night = os.path.join(root, "nights", s["night"])
    assert {p["case"] for p in s["problems"]} == {"b"}
    assert "from the previous night" in s["problems"][0]["problem"] and not os.path.exists(os.path.join(night, "FAILED"))
    assert len(open(os.path.join(root, "history.jsonl"), encoding="utf-8").read().splitlines()) == 3
    assert len(open(os.path.join(root, "guard.jsonl"), encoding="utf-8").read().splitlines()) == 4    # two real nights; not the dry run


@pytest.mark.skipif(os.name == "nt", reason="the nightly guard runs on Linux (flock)")
def test_forced_failure_and_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(ng.shutil, "which", lambda name: None)
    root = _root(tmp_path, dict(a=0.6, b=0.6))
    assert _run(root, "--force-fail", "--dry-run") == 2
    s = _summaries(root)[-1]
    assert s["forced_failure"] and [p["case"] for p in s["problems"]] == ["a"] and "FAILED" in s["problems"][0]["problem"]
    assert ng.previous_summary(str(root), "") is None       # a forced failure is never the previous night
    assert not os.path.exists(os.path.join(root, "guard.jsonl"))
    (root / "code" / "values.json").write_text(json.dumps(dict(crash=True)), encoding="utf-8")
    assert _run(root) == 2
    s = _summaries(root)[-1]
    night = os.path.join(root, "nights", s["night"])
    assert s["status"] == "FAILED" and "exit status 3" in s["crash"]
    assert {p["case"] for p in s["problems"]} == {"a", "b"}         # no rows: every case "no result"
    assert os.path.exists(os.path.join(night, "FAILED"))


def test_issue_text_carries_no_machine_details(monkeypatch):
    """Issue texts (opened on GitHub) hold no paths, user or host name: the nightly folder becomes <root>, other
    absolute paths <path>, the user's name <user>, the host's <host> (the first test issue carried them)."""
    import getpass
    import socket
    monkeypatch.setattr(getpass, "getuser", lambda: "labuser")
    monkeypatch.setattr(socket, "gethostname", lambda: "gpubox.example.org")
    t = ng.scrub("FileNotFoundError('no project at /srv/nightly/nights/x/p') and /mnt/disk2/a/b.mrc and C:\\Users\\u\\m\n"
                 "[gpu] waiting: GPU 0: labuser's process 12, on gpubox", "/srv/nightly")
    assert "<root>/nights/x/p" in t and "/mnt/" not in t and "C:" not in t and t.count("<path>") == 2
    assert "labuser" not in t and "<user>'s process" in t and "gpubox" not in t and "on <host>" in t


def test_scrub_machine_identifiers(monkeypatch):
    """The guard's log (whose last 40 lines go into an issue) names the GPU it holds by UUID; paths under
    /srv, /var, /gpfs, /media, /net, ~ ..., IP addresses, e-mail addresses and internal host names are replaced too,
    while the issue's own content (relative paths, URLs, numbers, times, commits) stays."""
    import getpass
    import socket
    monkeypatch.setattr(getpass, "getuser", lambda: "labuser")
    monkeypatch.setattr(socket, "gethostname", lambda: "gpubox.example.org")
    monkeypatch.setattr(socket, "getfqdn", lambda *a: "gpubox.lab.example.org")
    lines = {
        "[guard] GPU 0 (GPU-11111111-1111-1111-1111-111111111111) held": "[guard] GPU 0 (<gpu>) held",
        "MIG-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa busy": "<gpu> busy",
        "job 6f1c2d3e-0a1b-4c5d-8e9f-001122334455 done": "job <uuid> done",
        "read /srv/cryo/set1/particles.star": "read <path>",
        "cache /var/lib/celeris/x.db, model /gpfs/proj/m.cif": "cache <path>, model <path>",
        "('/media/disk2/a.mrc')": "('<path>')",
        "/net/fileserver/export/x and /scratch/run/y and /mnt/e/z": "<path> and <path> and <path>",
        "config ~/.config/celeris/lanes.yaml": "config <path>",
        "dashboard at http://198.51.100.7:8765/project": "dashboard at http://<ip>:8765/project",
        "nfs 203.0.113.9:/export/a rw": "nfs <ip>:<path> rw", "at 203.0.113.9:/x": "at <ip>:/x",
        "peer fe80::1ff:fe23:4567:890a": "peer <ip>",
        "mail someone@lab.example.org": "mail <email>",
        "ssh node7.lab.internal and head-1.cluster.lan": "ssh <host> and <host>",
        "on gpubox (gpubox.lab.example.org), user labuser": "on <host> (<host>), user <user>",
        "| case_a | mm_3.5_3 | 0.6012 | 0.6 | 0.0012 | - | - | ok | 12.0 |":
            "| case_a | mm_3.5_3 | 0.6012 | 0.6 | 0.0012 | - | - | ok | 12.0 |",
        "02:00:01 commit fbd8b90e, scripts/regression_guard.py run, https://github.com/o/r/issues/3":
            "02:00:01 commit fbd8b90e, scripts/regression_guard.py run, https://github.com/o/r/issues/3",
        "missing /srv/nightly/nights/x/p": "missing <root>/nights/x/p",
    }
    for line, want in lines.items():
        assert ng.scrub(line, "/srv/nightly") == want, line


@pytest.mark.skipif(os.name == "nt", reason="the nightly guard runs on Linux (flock)")
def test_tries_by_hand_are_never_the_previous_night(tmp_path, monkeypatch):
    """A dry run, a --test-issue run and an --only run between two nights are not "the previous night":
    night 3 compares with night 1 (a 0.40 in between would have hidden a drop or invented a gain)."""
    monkeypatch.setattr(ng.shutil, "which", lambda name: None)
    root = _root(tmp_path, dict(a=0.60, b=0.60))
    assert _run(root) == 0
    first = _summaries(root)[-1]["night"]
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.40, b=0.40)), encoding="utf-8")
    for extra in (["--dry-run"], ["--test-issue"], ["--only", "a"]):
        _run(root, *extra)
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.60, b=0.60)), encoding="utf-8")
    assert _run(root) == 0
    last = max(_summaries(root), key=lambda s: s["started"] + s["night"])
    assert last["previous_night"] == first and {t["case"]: t["previous"] for t in last["table"]} == dict(a=0.6, b=0.6)


def test_more_than_nine_runs_a_day_sort_by_start(tmp_path):
    """<date>_10 is later than <date>_9 (a name sort put it first); the start time decides."""
    root = tmp_path / "n"
    for k in range(1, 12):
        d = root / "nights" / ("2026-11-21" if k == 1 else f"2026-11-21_{k}")
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(dict(night=d.name, started=f"2026-11-21T10:{k:02d}:00",
                                                        rows=[dict(case="a")], commit=f"c{k}")), encoding="utf-8")
    assert ng.previous_summary(str(root), "")["night"] == "2026-11-21_11"
    same = root / "nights" / "2026-11-21_11" / "summary.json"         # same start second: the run number decides
    same.write_text(json.dumps(dict(night="2026-11-21_11", started="2026-11-21T10:10:00", rows=[dict(case="a")])), encoding="utf-8")
    assert ng.previous_summary(str(root), "")["night"] == "2026-11-21_11"
    assert ng.previous_summary(str(root), str(root / "nights" / "2026-11-21_11"))["night"] == "2026-11-21_10"


@pytest.mark.skipif(os.name == "nt", reason="the nightly guard runs on Linux (flock)")
def test_honesty_rows_in_a_night(tmp_path, monkeypatch):
    """A night with honesty rows writes STATUS.txt and issue texts (no metric: "-"); a failed check is a problem, and
    so is a check guard.json's "honesty" names that has no row."""
    monkeypatch.setattr(ng.shutil, "which", lambda name: None)    # no gh
    root = _root(tmp_path, dict(a=0.601, b=0.600, honesty={"t0": "ok"}))
    assert _run(root) == 0
    status = open(os.path.join(root, "STATUS.txt"), encoding="utf-8").read()
    assert "honesty:t0" in status and "None" not in status
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.601, b=0.600, honesty={"t0": "HONESTY FAILED"})), encoding="utf-8")
    assert _run(root, "--dry-run") == 1
    s = _summaries(root)[-1]
    assert [p["case"] for p in s["problems"]] == ["honesty:t0"]
    issue = open(os.path.join(root, "nights", s["night"], "issue_honesty_t0.md"), encoding="utf-8").read()
    assert "| honesty:t0 | - |" in issue and "None" not in issue
    cfg = json.loads((root / "guard.json").read_text(encoding="utf-8"))
    (root / "guard.json").write_text(json.dumps(dict(cfg, honesty=["t0", "t1"])), encoding="utf-8")
    (root / "code" / "values.json").write_text(json.dumps(dict(a=0.601, b=0.600, honesty={"t0": "ok"})), encoding="utf-8")
    assert _run(root, "--dry-run") == 2
    s = _summaries(root)[-1]
    assert [(p["case"], p["problem"].split(":")[0]) for p in s["problems"]] == [("honesty:t1", "no result")]


def test_honesty_rows_are_problems_unless_ok():
    """The guard's honesty checks (rows "honesty:<test>", no metric) are in the night's table; one not ok is a problem."""
    cfg = dict(cases=[dict(name="a", metric="mm_3.5_3", baseline=0.6, tolerance=0.004)])
    rows = {"a": dict(case="a", verdict="ok", **{"mm_3.5_3": 0.6}),
            "honesty:t0": dict(case="honesty:t0", verdict="ok", seconds=9.0),
            "honesty:t1": dict(case="honesty:t1", verdict="HONESTY FAILED", error="assert 10.1 > 14.0")}
    table, problems = ng.compare(cfg, rows, None, None)
    assert [e["case"] for e in table] == ["a", "honesty:t0", "honesty:t1"]
    assert [e["case"] for e in problems] == ["honesty:t1"] and "10.1" in problems[0]["problem"]
    assert [e["case"] for e in ng.compare(cfg, rows, None, ["a"])[0]] == ["a"]
