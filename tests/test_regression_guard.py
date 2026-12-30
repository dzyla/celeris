# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/regression_guard.py without a GPU: verdicts against the tolerance, the metric key from the bands (the scorer's
:g format), accept writing the last run's scores as baselines, run's exit status with a case that regressed (run_case
replaced)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import regression_guard as rg  # noqa: E402
import pytest  # noqa: E402

RUN_HONESTY = rg.run_honesty            # (the fixture below replaces it in every test)


@pytest.fixture(autouse=True)
def _no_honesty_runs(monkeypatch):
    """The real honesty checks are refinements (minutes on a CPU): every test here sees none unless it sets its own."""
    monkeypatch.setattr(rg, "run_honesty", lambda log, gid=None, expected=(): [])


def _cfg(tmp_path, **case):
    c = dict(name="a", project="p", type="Refine3D", model="m.cif", bands=["3.5,3.0", "4.5,3.2"], baseline=0.6139)
    c.update(case)
    p = tmp_path / "guard.json"
    p.write_text(json.dumps(dict(results=str(tmp_path / "guard.jsonl"), cases=[c])), encoding="utf-8")
    return str(p)


def test_metric_and_verdicts(tmp_path):
    case = rg.load(_cfg(tmp_path))["cases"][0]
    assert case["metric"] == "mm_3.5_3" and case["tolerance"] == rg.TOLERANCE
    assert rg.load(_cfg(tmp_path, region_mask_job=90))["cases"][0]["metric"] == "mm_band1"
    assert rg.verdict(case, {"mm_3.5_3": 0.6135}) == "ok"
    assert rg.verdict(case, {"mm_3.5_3": 0.6050}) == "REGRESSION"
    assert rg.verdict(case, {"mm_3.5_3": 0.6250}) == "better"
    assert rg.verdict(dict(case, baseline=None), {"mm_3.5_3": 0.6}) == "no baseline"


def test_run_exit_status_and_accept(tmp_path, monkeypatch):
    import celeris.cli
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(celeris.cli, "_hold_gpus", lambda *a, **k: None)
    monkeypatch.setattr(rg, "run_case", lambda case, tag, keep, log: {"case": "a", "job": "j", "seconds": 10.0,
                                                                      "mm_3.5_3": 0.5863})
    assert rg.main(["run", cfg]) == 1                        # 0.5863 vs 0.6139: a regression
    row = json.loads(open(tmp_path / "guard.jsonl", encoding="utf-8").read().splitlines()[-1])
    assert row["verdict"] == "REGRESSION" and row["delta"] == -0.0276
    assert rg.main(["accept", cfg]) == 0
    case = json.load(open(cfg, encoding="utf-8"))["cases"][0]
    assert case["baseline"] == 0.5863 and case["baseline_seconds"] == 10.0
    assert rg.main(["run", cfg]) == 0                        # now the baseline itself


def test_a_noisy_case_is_judged_on_the_mean_of_its_repeats(tmp_path, monkeypatch):
    """A case with "repeats": 3 runs three times and is judged on the mean (one run of a case whose repeats spread
    0.0035 is 0.0045 under a baseline that is the mean: REGRESSION on that run alone); the row keeps each run's score,
    their spread and jobs, `accept` takes the mean. A case without repeats runs once, as before; a real drop of the
    mean is still a regression."""
    import celeris.cli
    monkeypatch.setattr(celeris.cli, "_hold_gpus", lambda *a, **k: None)
    scores = iter([0.6094, 0.6129, 0.6129])
    calls = []

    def fake(case, tag, keep, log):
        calls.append(case["name"])
        return {"case": "a", "job": f"j{len(calls)}", "seconds": 10.0 * len(calls), "mm_3.5_3": next(scores)}
    monkeypatch.setattr(rg, "run_case", fake)
    one = _cfg(tmp_path, baseline=0.6139)
    assert rg.main(["run", one, "--no-honesty"]) == 1 and len(calls) == 1      # one run: 0.6094, -0.0045
    scores = iter([0.6094, 0.6129, 0.6129])
    calls.clear()
    cfg = _cfg(tmp_path, baseline=0.6139, repeats=3)
    assert rg.main(["run", cfg, "--no-honesty"]) == 0 and len(calls) == 3
    row = json.loads(open(tmp_path / "guard.jsonl", encoding="utf-8").read().splitlines()[-1])
    assert row["mm_3.5_3"] == 0.61173 and row["runs"] == [0.6094, 0.6129, 0.6129] and row["spread"] == 0.0035
    assert row["jobs"] == ["j1", "j2", "j3"] and row["seconds"] == 20.0 and row["verdict"] == "ok"
    assert rg.main(["accept", cfg]) == 0
    assert json.load(open(cfg, encoding="utf-8"))["cases"][0]["baseline"] == 0.61173
    scores = iter([0.6060, 0.6070, 0.6065])
    assert rg.main(["run", cfg, "--no-honesty"]) == 1                           # the mean 0.6065: -0.0052
    for bad in (None, float("nan")):                                           # a repeat without a score: FAILED,
        scores = iter([0.6139, bad, 0.6139])                                    # not the first run's score
        assert rg.main(["run", cfg, "--no-honesty"]) == 2
        row = json.loads(open(tmp_path / "guard.jsonl", encoding="utf-8").read().splitlines()[-1])
        assert row["verdict"] == "FAILED" and "no score" in row["error"]
    assert rg.verdict(rg.load(one)["cases"][0], {"mm_3.5_3": float("nan")}) == "no score"


def test_failed_case_exit_2(tmp_path, monkeypatch):
    import celeris.cli
    monkeypatch.setattr(celeris.cli, "_hold_gpus", lambda *a, **k: None)

    def boom(*a):
        raise RuntimeError("no GPU")
    monkeypatch.setattr(rg, "run_case", boom)
    assert rg.main(["run", _cfg(tmp_path)]) == 2


def test_honesty_checks_run_before_the_cases(tmp_path, monkeypatch):
    """Every run first runs tests/test_refine_honesty.py (a failed check: a row "honesty:<test>" HONESTY FAILED and exit
    status 1, a check not run: exit 2); --no-honesty skips them, --only runs them when named."""
    import celeris.cli
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(celeris.cli, "_hold_gpus", lambda *a, **k: None)
    monkeypatch.setattr(rg, "run_case", lambda case, tag, keep, log: {"case": "a", "job": "j", "seconds": 10.0,
                                                                      "mm_3.5_3": 0.6139})
    seen = []

    def fake(*verdicts):
        monkeypatch.setattr(rg, "run_honesty", lambda log, gid, expected: seen.append((gid, expected)) or
                            [dict(case=f"honesty:t{i}", verdict=v, seconds=1.0) for i, v in enumerate(verdicts)])
    fake("ok", "ok")
    assert rg.main(["run", cfg, "--gpu", "1"]) == 0
    assert seen[-1] == (1, rg.HONESTY_EXPECTED)
    fake("ok", "HONESTY FAILED")
    assert rg.main(["run", cfg]) == 1
    fake("FAILED")
    assert rg.main(["run", cfg]) == 2
    assert rg.main(["run", cfg, "--no-honesty"]) == 0
    assert rg.main(["run", cfg, "--only", "a"]) == 0
    assert rg.main(["run", cfg, "--only", "a", "honesty"]) == 2
    rows = [json.loads(x) for x in open(tmp_path / "guard.jsonl", encoding="utf-8").read().splitlines()]
    assert [r["case"] for r in rows[:3]] == ["honesty:t0", "honesty:t1", "a"]
    assert all(r.get("commit") for r in rows)


JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">
<testcase classname="tests.test_refine_honesty" name="test_a" time="2.5"/>
<testcase classname="tests.test_refine_honesty" name="test_b[True]" time="3.0"><failure message="assert 10.1 &gt; 14.0">x</failure></testcase>
<testcase classname="tests.test_refine_honesty" name="test_c" time="0.1"><error message="CUDA error">x</error></testcase>
<testcase classname="tests.test_refine_honesty" name="test_d" time="0.0"><skipped type="pytest.skip" message="needs a GPU"/></testcase>
</testsuite></testsuites>"""


def test_honesty_rows_from_pytest_report(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text(JUNIT, encoding="utf-8")
    rows = {r["case"]: r for r in rg.honesty_rows(str(p))}
    assert rows["honesty:test_a"] == dict(case="honesty:test_a", verdict="ok", seconds=2.5)
    assert rows["honesty:test_b[True]"]["verdict"] == "HONESTY FAILED" and "10.1" in rows["honesty:test_b[True]"]["error"]
    assert rows["honesty:test_c"]["verdict"] == "FAILED"
    assert rows["honesty:test_d"]["verdict"] == "FAILED" and "skipped" in rows["honesty:test_d"]["error"]


def test_run_honesty_expects_every_check(monkeypatch):
    """A check that is expected but not reported, or no report at all (pytest missing, a crash), is FAILED; the pytest
    process gets the guard's GPU as its only one."""
    calls = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout, xml=JUNIT):
        calls.append(env["CUDA_VISIBLE_DEVICES"])
        junit = next(c.split("=", 1)[1] for c in cmd if c.startswith("--junitxml="))
        if xml:
            open(junit, "w", encoding="utf-8").write(xml)
        from types import SimpleNamespace
        return SimpleNamespace(stdout="", stderr="" if xml else "No module named pytest", returncode=4)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
    monkeypatch.setattr(rg.subprocess, "run", fake_run)
    rows = {r["case"]: r for r in RUN_HONESTY(lambda *a: None, 1, ("test_a", "test_e"))}
    assert calls[-1] == "GPU-bbb"
    assert rows["honesty:test_a"]["verdict"] == "ok"
    assert rows["honesty:test_e"] == dict(case="honesty:test_e", verdict="FAILED", error="expected check not reported")
    monkeypatch.setattr(rg.subprocess, "run", lambda *a, **k: fake_run(*a, **k, xml=""))
    rows = RUN_HONESTY(lambda *a: None, 0, ("test_a",))
    assert rows[0]["case"] == "honesty:run" and rows[0]["verdict"] == "FAILED" and "pytest" in rows[0]["error"]
    assert rows[1] == dict(case="honesty:test_a", verdict="FAILED", error="expected check not reported")


def test_opt_in_honesty_checks_are_deselected_without_their_variable(monkeypatch):
    """The "external" prior arm runs only with CELERIS_HONESTY_PRIOR set; without it the pytest command deselects it
    (so its skips do not read FAILED every night), and no expected check is opt-in."""
    cmds = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        cmds.append(cmd)
        junit = next(c.split("=", 1)[1] for c in cmd if c.startswith("--junitxml="))
        open(junit, "w", encoding="utf-8").write(JUNIT)
        from types import SimpleNamespace
        return SimpleNamespace(stdout="", stderr="", returncode=0)
    monkeypatch.setattr(rg.subprocess, "run", fake_run)
    monkeypatch.delenv("CELERIS_HONESTY_PRIOR", raising=False)
    RUN_HONESTY(lambda *a: None, None, ())
    assert cmds[-1][-2:] == ["-k", "not external and not pad1_noise_resolution_open_problem and "
                                   "not symmetric_noise_from_a_coarse_start_open_problem"]
    monkeypatch.setenv("CELERIS_HONESTY_PRIOR", "/x/prior.py:factory")
    RUN_HONESTY(lambda *a: None, None, ())
    assert cmds[-1][-2:] == ["-k", "not pad1_noise_resolution_open_problem and "      # (the known open problems
                                   "not symmetric_noise_from_a_coarse_start_open_problem"]      # stay out)
    assert not any(k in n for n in rg.HONESTY_EXPECTED
                   for k in list(rg.HONESTY_OPT_IN.values()) + list(rg.HONESTY_KNOWN_OPEN))


def test_expected_honesty_checks_are_collected():
    """HONESTY_EXPECTED names tests that pytest collects from tests/test_refine_honesty.py (renamed, moved into a class
    or dropped from a parametrisation: this fails before a guard run would report them missing)."""
    import subprocess
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          os.path.join("tests", "test_refine_honesty.py")], cwd=root, capture_output=True, text=True,
                         env=dict(os.environ, CELERIS_DEVICE="cpu"), timeout=600).stdout
    got = {line.split("::", 1)[1].strip() for line in out.splitlines() if "::" in line}
    assert set(rg.HONESTY_EXPECTED) <= got, (sorted(got), out[-2000:])


def test_show_lists_honesty_checks_the_newest_run_did_not_report_apart(tmp_path, capsys):
    """STATUS.txt is `show`: an opt-in arm recorded as FAILED in an earlier run and deselected since must not read as a
    current failure next to the newest run's rows; a failure in the newest run still reads FAILED."""
    cfg = _cfg(tmp_path)
    old = "honesty:test_prior_noise_reports_nothing_past_the_start[external]"
    rows = [dict(case=old, verdict="FAILED", commit="1dd9c9fb", t="2026-11-30T04:09:08"),
            dict(case="honesty:test_poses_come_back_at_high_snr", verdict="ok", commit="bdee221e",
                 t="2026-12-06T04:09:37"),
            dict(case="honesty:test_reported_resolution_is_the_maps", verdict="HONESTY FAILED", commit="bdee221e",
                 t="2026-12-06T04:09:38")]
    with open(tmp_path / "guard.jsonl", "w", encoding="utf-8") as fo:
        fo.write("".join(json.dumps(r) + "\n" for r in rows))
    assert rg.main(["show", cfg]) == 0
    lines = {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("honesty:")}
    assert "not run since" in lines[old] and "last FAILED 1dd9c9fb" in lines[old]
    assert lines[old].split()[1] != "FAILED"
    assert lines["honesty:test_poses_come_back_at_high_snr"].split()[1] == "ok"
    assert "HONESTY FAILED" in lines["honesty:test_reported_resolution_is_the_maps"]
    assert "not run since" not in lines["honesty:test_reported_resolution_is_the_maps"]
