# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Benchmark result files keep no paths: scripts/public_record.py replaces them and records an anonymous case ID."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from public_record import public_arguments  # noqa: E402


def test_arguments_without_paths():
    args = dict(input="/data/x/particles.star", root="/home/u/prj", out="/tmp/r.json", profile=None, classes=25,
                modes=["hard", "soft"], baseline_engine="engine-before.py", current_params={})
    rec = public_arguments(args, "case_01")
    assert rec["case"] == "case_01" and rec["input"] == rec["root"] == rec["baseline_engine"] == "<private>"
    assert "out" not in rec and "profile" not in rec and rec["classes"] == 25 and rec["modes"] == ["hard", "soft"]


def test_clean_existing_records(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(dict(arguments=dict(input="/tmp/a.star", out="/tmp/r.json"), results=[dict(seconds=1.0)])), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/public_record.py"), str(f), "--case", "case_02"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(f.read_text(encoding="utf-8"))["arguments"] == dict(case="case_02", input="<private>")
    f.write_text(json.dumps(dict(arguments={}, results=[dict(map="/home/u/map.mrc")])), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/public_record.py"), str(f)], capture_output=True, text=True)
    assert r.returncode == 1 and "results[0].map" in r.stdout


def test_committed_records_are_clean():
    from public_record import leftovers, pathlike
    # CELERIS_RECORD_DIRS: more folders of records to check (os.pathsep-separated, relative to the repository)
    more = [d for d in os.environ.get("CELERIS_RECORD_DIRS", "").split(os.pathsep) if d]
    files = sorted((ROOT / "records/data").glob("*.json")) + [f for d in more for f in sorted((ROOT / d).glob("*.json"))]
    assert files
    for f in files:
        rec = json.loads(f.read_text(encoding="utf-8"))
        assert not leftovers(rec), (f.name, leftovers(rec))
        args = rec.get("arguments", {}) if isinstance(rec, dict) else {}     # (a record may be a list of rows)
        assert not [v for v in args.values() if pathlike(v) and v != "<private>"], f.name


def test_placeholders_and_repository_files_are_not_leftovers():
    from public_record import leftovers
    rec = dict(made_by="scripts/public_record.py (clean)", source="<run dir>/arms/eval.json", pattern="*.mrcs",
               page="records/README.md", where="/srv/run/eval.json", other="runs/a/eval.json")
    assert sorted(w for w, _ in leftovers(rec)) == [".other", ".where"]


def test_files_a_release_does_not_ship_are_leftovers():
    """internal/ is export-ignored: a record citing a file there passes in the development tree but names a file the
    release tree has not (the public test run failed on such a record)."""
    from public_record import leftovers
    rec = dict(harness="internal/docs/release-records.md (its rules)", ci=".github/workflows/tests-self-hosted.yml",
               page="records/README.md")
    assert sorted(w for w, _ in leftovers(rec)) == [".ci", ".harness"]


def test_units_and_relion_job_paths_are_not_paths():
    from public_record import pathlike
    assert not pathlike("the header gives 1.000 A/px (particles 0.870 Å/px), 65.53 e/A2")
    assert not pathlike("`which relion_refine` --i Extract/job010/particles.star --o Class2D/job007/run --pool 30")
    assert pathlike("relion_refine --i Extract/job010/particles.star --ref /data/home/u/ref.mrc")
    assert pathlike("runs/job010/particles.star") and pathlike("/srv/A/px") and pathlike("map.mrc")


def test_walltime_rows_are_anonymous(tmp_path, capsys, monkeypatch):
    """csbench_walltime must not print or record the private row labels (data set names): the record and the log name
    rows by their anonymous id only, and job labels are not copied."""
    import csbench_walltime as cw
    cs = tmp_path / "cs" / "J1"
    cs.mkdir(parents=True)
    t = {k: {"$date": f"2026-01-01T00:00:0{i}Z"} for i, k in enumerate(
        ("created_at", "queued_at", "launched_at", "started_at", "running_at", "completed_at"))}
    (cs / "job.json").write_text(json.dumps(dict(job_type="class_2D", status="completed", **t)), encoding="utf-8")
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([dict(id="C2D-9", row="2D, SECRETSET 1,000", cs=["J1"], note="SECRETSET note"),
                                dict(row="2D, OTHERSET", cs=["J1"])]), encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["x", str(rows), str(out), "--cs-project", str(tmp_path / "cs")])
    cw.main()
    printed = capsys.readouterr().out
    rec = out.read_text(encoding="utf-8")
    assert "SECRET" not in printed + rec and "OTHERSET" not in printed + rec
    assert [r["row"] for r in json.loads(rec)["rows"]] == ["C2D-9", "R02"]


def test_evaluation_gpu_commands_hold_a_ledger_slot():
    """Evaluation scripts select the GPU through celeris.gpu (no torch.cuda.set_device) and every
    command that works on the GPU itself takes a ledger slot (eval_gpu.held_gpu)."""
    import re
    for f in ("denmod_calibration.py", "helical_null_control.py", "sidechain_eval.py", "sidechain_heldout.py"):
        src = (ROOT / "scripts" / f).read_text(encoding="utf-8")
        assert not re.search(r"torch\.cuda\.(set_device|is_available|get_device_name)", src), f
        assert "held_gpu(" in src, f
    import helical_null_control as hn
    assert set(hn.GPU_COMMANDS) == {"synthetic", "fixed", "edge", "nullband"}


def _fake_gpus(monkeypatch, grant):
    """celeris.gpu with two GPUs and a ledger that grants `grant` (uuids) for candidates; records the calls."""
    from types import SimpleNamespace
    from celeris import gpu, gpulock
    calls = dict(hold=[], current=[])
    monkeypatch.setattr(gpu, "default", lambda: "cuda")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: str(d).startswith("cuda"))
    monkeypatch.setattr(gpu, "count", lambda: 2)
    monkeypatch.setattr(gpu, "uuid", lambda i: f"GPU-{i}")
    monkeypatch.setattr(gpu, "device", lambda i: f"cuda:{i}")
    monkeypatch.setattr(gpu, "set_device", lambda d: calls["current"].append(str(d)))

    def hold(uuids=None, candidates=None, **k):
        calls["hold"].append(dict(uuids=uuids, candidates=candidates))
        return SimpleNamespace(uuids=list(uuids) if uuids else list(grant), fds=[])
    monkeypatch.setattr(gpulock, "process_hold", hold)
    monkeypatch.setattr(gpulock, "release_process_holds", lambda h: None)
    return calls


def test_synthetic_holds_the_gpus_it_asks_for(monkeypatch, tmp_path):
    """synthetic must not hold whichever GPU the ledger granted first while passing --gpus (default 0) to
    Session.load. With --gpus 1 and GPU 0 free, GPU 1 is held, made current and given to the load; with --gpus auto
    the granted GPU (here 1, not the first visible) is what the load gets."""
    import helical_null_control as hn
    seen = []
    monkeypatch.setattr(hn, "synthetic", lambda a: seen.append(a.gpus))
    calls = _fake_gpus(monkeypatch, grant=["GPU-1"])
    monkeypatch.setattr(sys, "argv", ["x", "synthetic", "--gpus", "1", "--out", str(tmp_path / "o.json")])
    hn.main()
    assert calls["hold"][-1]["uuids"] == ["GPU-1"] and calls["current"][-1] == "cuda:1" and seen[-1] == "1"
    monkeypatch.setattr(sys, "argv", ["x", "synthetic", "--gpus", "auto", "--out", str(tmp_path / "o.json")])
    hn.main()
    assert calls["hold"][-1]["candidates"] == ["GPU-0", "GPU-1"] and calls["current"][-1] == "cuda:1" and seen[-1] == "1"


def test_repository_files_may_be_cited():
    """A record may cite a file of the repository by its relative path (its protocol, a sibling record); absolute paths,
    home paths, '..' and files the repository does not have stay leftovers."""
    from public_record import leftovers
    rec = {"protocol": "records/benchmarks/residue-trim.md", "a": "/srv/data/x.mrc",
           "b": "~/proj/run.star", "c": "records/benchmarks/../../etc/passwd", "d": "records/benchmarks/no-such-file.md"}
    assert [k for k, _ in leftovers(rec)] == [".a", ".b", ".c", ".d"]


def test_web_addresses_are_not_paths():
    """In a record's results a web address is a public source (a price quote, a vendor page), not a place on a machine;
    a path written beside it still is. A script argument that is an address stays <private> (it can name a host)."""
    from public_record import leftovers, pathlike, public_arguments
    assert not pathlike("https://rtx.live/gpus/rtx-a6000", web=True)
    assert not pathlike("eBay listing, http://www.example.com/p/N82E16888892001?x=1 (3 lowest asks)", web=True)
    assert pathlike("https://example.com/a and /srv/data/x.mrc", web=True) and pathlike("file:///srv/data/x.mrc", web=True)
    assert leftovers({"src": ["https://example.com/a/b", "ftp://host/x.mrc"]}) == [(".src[1]", "ftp://host/x.mrc")]
    assert pathlike("http://localhost:8765/project") and public_arguments({"url": "http://localhost:8765/p"}) == {"url": "<private>"}


def test_an_address_of_a_machine_is_still_a_leftover():
    """Only addresses of public sites are exempt: one naming a machine (no dotted host, an IP address, localhost, a
    .local name, a port), carrying a user or password, or holding a path in its query is reported as a leftover."""
    from public_record import leftovers, pathlike, public_web
    for url in ("http://labhost:8765/project?root=/srv/proj", "http://192.0.2.10:8765/x", "http://[::1]:8765/p",
                "http://localhost:8080/home/u/raw.mrc", "https://lab.local/p", "https://example.org:8443/p",
                "https://user:pw@example.org/x", "https://example.org/x?file=/home/user/data.mrc",
                "https://example.org/x?f=%2Fsrv%2Fx.mrc", "https://example.org/x?f=C:\\data\\x.mrc",
                "http://localhost./", "http://lab.local./x", "http://[v1.a.b]/", "https://example.org/?f=%5C%5Csrv%5Cshare",
                "https://example.org/?f=~/x.mrc", "http://0x7f.0.0.1/", "https://example.org/?f=../data/x",
                "https://example.org/view?file=data/run.mrc"):
        assert not public_web(url), url
        assert pathlike(url, web=True), url
        assert leftovers({"src": url}) == [(".src", url)], url
    for url in ("https://github.com/owner/repo/blob/v1/docs/x.md", "https://www.ebi.ac.uk/empiar/EMPIAR-10204/",
                "http://www.example.com/p/N82E16888892001?x=1", "https://example.org/?q=~foo",
                "https://example.org/?q=a%26%2Fb"):
        assert public_web(url) and not pathlike(url, web=True), url


def test_a_long_sentence_is_reported_not_a_crash():
    """A path-like string longer than the file system allows for a name (a note of several sentences) is a leftover to
    report: checking it as a repository file must not raise OSError (ENAMETOOLONG)."""
    from public_record import in_repo, leftovers
    note = "rerun at the release code; " * 20 + "records/benchmarks/initialmodel-runs.md has the arms"
    assert len(note) > 300 and not in_repo(note)
    assert leftovers({"note": note}) == [(".note", note)]
