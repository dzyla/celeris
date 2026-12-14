# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Report issue (issuereport.py, issuereport_api.py, web/issuereport.js): a failed job's report for GitHub - title,
sections, the frame in Celeris code, the 150 run-log lines before the error, and every scrub rule (the text leaves the
machine). CPU only: a project in a temporary folder with a hand-written failed job."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from urllib.parse import unquote

import pytest

from celeris import issuereport as ir
from celeris.project import Project

STEM = "FoilHole_31415_Data_27182_81_20251010_123456_fractions"
LABEL = "zorbanase_secret_run"
SAMPLE = "Zorbanase complex"
TOKEN = "ghp_" + "A1b2C3d4" * 5
IP = "198.51.100.42"
EMAIL = "someone.private@example.org"
STAMP = "2026-11-17 10:00:"


def _user():
    return ir.getpass_user()


@pytest.fixture
def failed(tmp_path):
    """A project 'ZorbProjAlpha' with movies, a sample record, an Extract job and a failed Refine3D with a private label,
    an api_token parameter and a run log with absolute paths, a host, an IP, an e-mail and a token in it."""
    root = tmp_path / "ZorbProjAlpha"
    prj = Project(str(root), sync_maps=False)
    with prj._db() as c:
        for i, s in enumerate([STEM, STEM.replace("31415", "31416")]):
            c.execute("INSERT INTO movies (path, stem, subdir, fingerprint, import_job, added) VALUES (?, ?, '', '', 1, 0)",
                      (f"/mnt/data/ZorbData/movies/{s}.tiff", s))
    from celeris import sample
    sample.save(prj, {"name": SAMPLE, "organism": "Zorbonia privatis",
                      "components": [{"name": "Zorbanase alpha", "uniprot": "Q9ZZZ1", "sequence": "MKVLAAGIVLLLA" * 4}],
                      "pdb": ["7QZX"], "emdb": ["EMD-54321"]})
    ext = prj.new_job("Extract", {}, label="zorb_particles")
    prj.set_status(ext, "finished", {})
    j = prj.new_job("Refine3D", {"max_res_a": 3.5, "symmetry": "D2", "api_token": TOKEN, "sym": "D2",
                                 "mask": f"{root}/jobs/mask_{LABEL}.mrc"}, inputs=[ext.id], label=LABEL)
    home = os.path.expanduser("~")
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(ir.__file__)))
    lines = [f"{STAMP}00 started: run (pid 4242 on {socket.gethostname()})",
             f"{STAMP}00 Celeris 0.9.0, commit 1234567890 (main), {pkg}/celeris, Python 3.12.3, torch 2.9.0+cu128",
             f"{STAMP}00 GPUs: 0 NVIDIA RTX 4500 Ada Generation (24 GB)"]
    lines += [f"{STAMP}{i % 60:02d} iteration {i}: 4.2 A" for i in range(200)]
    lines += [f"{STAMP}30 reading /mnt/data/ZorbData/movies/{STEM}.tiff and {root}/jobs/{j.name}/j{j.id:03d}_{STEM}.png",
              f"{STAMP}30 dashboard at http://{IP}:8765, mail {EMAIL}, password=hunter22 token: {TOKEN}",
              f"{STAMP}30 cache in {home}/celeris_cache/{SAMPLE.split()[0]}/x.npy on {socket.gethostname()}, by {_user()}",
              f"{STAMP}31 FAILED after 12.3 s: RuntimeError('CUDA error: an illegal memory access in {root}/jobs')",
              "Traceback (most recent call last):",
              f'  File "{pkg}/celeris/scheduler.py", line 980, in _run_job',
              "    spec.run(project, j, log=log)",
              f'  File "{pkg}/celeris/abinitio.py", line 1234, in refine_particles',
              "    acc = vol.backproject(x)",
              f'  File "{sys.prefix}/lib/python3.12/site-packages/torch/functional.py", line 7, in einsum',
              "    return _VF.einsum(equation, operands)",
              f"RuntimeError: CUDA error: an illegal memory access in {root}/jobs/{j.name}",
              f"{STAMP}32 nothing after"]
    with open(j.log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    prj.set_status(prj.job(j.id), "failed", {"error": f"RuntimeError: CUDA error: an illegal memory access in {root}/jobs",
                                             "seconds": 12.3})
    return prj, prj.job(j.id)


def test_report_sections_title_frame(failed):
    prj, j = failed
    r = ir.build(prj, j.id)
    assert r["title"].startswith("Refine3D failed: RuntimeError: CUDA error: an illegal memory access")
    assert len(r["title"]) <= ir.TITLE_CHARS
    b = r["body"]
    for sec in ("### What happened", "### Error", "### Job", "### Celeris", "### Environment", "### Project", "### Run log"):
        assert sec in b, sec
    assert "In Celeris code: `celeris/abinitio.py:1234` in `refine_particles`" in b
    assert "Traceback (most recent call last):" in b and "<python>/lib/python3.12/site-packages/torch/functional.py" in b
    assert "- Type: Refine3D, settings version" in b
    assert re.search(r"- Inputs: \d{3} Extract", b)
    assert "`max_res_a` = `3.5`" in b and "- Status: failed, ran 12 s" in b
    # the 150 lines before the FAILED line, not the traceback and not what came after it
    log = b.split("### Run log (150 lines before the error)")[1].split("```text\n")[1].split("\n```")[0].split("\n")
    assert len(log) == 150 and "token:" in log[-2] and "FAILED" not in "\n".join(log)
    assert "nothing after" not in b
    assert "2 jobs, 2 movies, 0 micrographs" in b
    md = ir.markdown(prj, j.id)
    assert md.startswith("# Refine3D failed: ")


def test_report_is_scrubbed(failed):
    prj, j = failed
    b = ir.build(prj, j.id)["body"]
    home = os.path.expanduser("~")
    for secret in (prj.root, "ZorbProjAlpha", LABEL, "zorb_particles", STEM, "31415", "ZorbData", IP, EMAIL, TOKEN,
                   "hunter22", home + "/", "Zorbanase", "Zorbonia", "Q9ZZZ1", "7QZX", "54321"):
        assert secret.lower() not in b.lower(), secret
    for w in (socket.gethostname(), socket.gethostname().split(".")[0], _user()):
        if w and len(w) >= 2:
            assert not re.search(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])", b, re.I), w
    for stand in ("<project>", "<movie>", "<ip>:8765", "<email>", "<hidden>", "<host>", "<path>/", j.name[:-len(LABEL) - 1] + "/"):
        assert stand in b, stand
    assert "api_token" not in b or "`api_token` = `<hidden>`" in b
    assert "`mask` = `<file>.mrc`" in b or "`mask` = `<a job or file of the project>`" in b


# ---------------------------------------------------------------------------------------------- one test per rule
def test_scrub_project_root_and_name(failed):
    prj, _ = failed
    s = ir.Scrubber(prj)
    assert s.text(f"open {prj.root}/jobs/x.mrc") == "open <project>/jobs/x.mrc"
    assert s.text("the ZorbProjAlpha project") == "the <project> project"


def test_scrub_home_user_host():
    s = ir.Scrubber(None, hosts=["gpu-node-17.cluster.example"])
    home = os.path.expanduser("~")
    assert s.text(f"{home}/notes/a/b.txt") == "~/<path>/b.txt"
    assert s.text(f"ran on {socket.gethostname()}") == "ran on <host>"
    assert s.text("node gpu-node-17.cluster.example and gpu-node-17") == "node <host> and <host>"
    u = _user()
    if u and len(u) >= 2 and u != "root":
        assert s.text(f"owner {u}.") == "owner <user>."


def test_scrub_other_absolute_paths_keep_known_folders():
    s = ir.Scrubber(None)
    assert s.text("read /mnt/disk2/MyLab/secret_set/m.tiff, ok") == "read <path>/m.tiff, ok"
    assert s.text(r"read C:\Users\x\Lab\m.tiff now") == r"read <path>\m.tiff now"
    assert s.text(f"{sys.prefix}/lib/python3.12/site-packages/torch/a.py").startswith("<python>/lib/")
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(ir.__file__)))
    assert s.text(f"{pkg}/celeris/engine.py") == "<celeris>/celeris/engine.py"
    assert s.text("see https://github.com/x/y/issues and 3.4 A/px") == "see https://github.com/x/y/issues and 3.4 A/px"


def test_scrub_labels(failed):
    prj, j = failed
    s = ir.Scrubber(prj)
    short = j.name[:-len(LABEL) - 1]
    assert j.name.endswith(LABEL) and s.text(f"jobs/{j.name}/j{j.id:03d}_run.log") == f"jobs/{short}/j{j.id:03d}_run.log"
    assert s.text(f"label {LABEL} done") == "label <label> done"


def test_scrub_movie_stems(failed):
    prj, _ = failed
    s = ir.Scrubber(prj)
    assert s.text(f"{STEM}.tiff") == "<movie>.tiff"
    assert s.text(f"j003_{STEM}.ps.png {STEM}_2") == "j003_<movie>.ps.png <movie>_2"
    assert s.text("FoilHole_99_Data_1 iteration 3") == "FoilHole_99_Data_1 iteration 3"     # not a stem of the project


def test_scrub_sample_record(failed):
    prj, _ = failed
    s = ir.Scrubber(prj, words=ir.sample_words(prj))
    out = s.text("Zorbanase complex from Zorbonia privatis, EMD-54321 emd_54321 7QZX 7qzx Q9ZZZ1 MKVLAAGIVLLLA")
    for w in ("Zorbanase", "Zorbonia", "54321", "7QZX", "7qzx", "Q9ZZZ1"):
        assert w not in out
    assert "<sample>" in out
    assert "protein" in s.text("protein density")                  # common words of a sample name stay


def test_scrub_emails():
    assert ir.Scrubber(None).text("mail a.b-c+d@lab.example.edu now") == "mail <email> now"


def test_scrub_paths_through_a_folder_named_like_an_address(tmp_path):
    """A folder named user@site.example.org (a cluster's home folders) is part of its path. The e-mail rule ran first and
    turned it into <email>, so the project's folder no longer matched its prefix and the folders around it stayed."""
    root = tmp_path / "u@lab.example.org" / "ZorbProjAlpha"
    s = ir.Scrubber(Project(str(root), sync_maps=False))
    out = s.text(f"read {root}/jobs/run.log and /scratch/site/u@lab.example.org/ZorbData/m.mrc, mail u@lab.example.org")
    assert out == "read <project>/jobs/run.log and <path>/m.mrc, mail <email>"


def test_scrub_a_user_name_shaped_like_an_address(monkeypatch):
    """This machine's user name user@site.example.org (a cluster's accounts) is <user>, as any user name; other addresses stay
    <email>."""
    monkeypatch.setattr(ir, "getpass_user", lambda: "u.name@site.example.org")
    s = ir.Scrubber(None)
    assert s.text("owner u.name@site.example.org, mail a.b@lab.example.org") == "owner <user>, mail <email>"


def test_scrub_secrets():
    s = ir.Scrubber(None)
    assert s.text("password=hunter22 API_KEY: abc123 secret_token='x y'") == "password=<hidden> API_KEY: <hidden> secret_token=<hidden>"
    assert s.text(f"git push https://me:{TOKEN}@github.com/x/y") == "git push https://<hidden>@github.com/x/y"
    assert s.text(f"use {TOKEN} here") == "use <hidden> here"
    assert s.text("Authorization: Bearer abcdefghijkl123") == "Authorization: Bearer <hidden>"
    assert s.value("api_token", "abc") == "<hidden>" and s.value("db_password", 5) == "<hidden>"
    assert s.value("ssh_key", "/home/x/.ssh/id") == "<hidden>"
    assert s.value("gain", "/data/lab/gain_ref.mrc") == "<file>.mrc"
    assert s.value("max_res_a", 3.5) == 3.5


def test_scrub_secrets_in_json_and_dict_text():
    """Quoted field names, as JSON and Python dictionaries print them in exceptions and logs."""
    import json
    s = ir.Scrubber(None)
    for text, secret in ((json.dumps({"api_key": "abcdefSECRET123", "box": 256}), "abcdefSECRET123"),
                         (str({'password': 'hunter22', 'box': 256}), "hunter22"),
                         ('{"password":"hun\\"ter22","n": 1}', "ter22"),
                         ('{"auth_token": 12345678}', "12345678"),
                         ("settings {'db_password': \"it's\", 'x': 1}", "it's")):
        out = s.text(text)
        assert secret not in out and "<hidden>" in out, (text, out)
    assert s.text(json.dumps({"api_key": "abc", "box": 256})) == '{"api_key": <hidden>, "box": 256}'
    assert s.text(str({'password': 'hunter22', 'box': 256})) == "{'password': <hidden>, 'box': 256}"


def test_scrub_ip_addresses():
    s = ir.Scrubber(None)
    assert s.text(f"at {IP} and {IP}:8765") == "at <ip> and <ip>:8765"
    assert s.text("v6 fe80::1ff:fe23:4567:890a end") == "v6 <ip> end"
    assert s.text("12:30:05 x[::2] torch 2.9.0+cu128 0.5 1.2.3") == "12:30:05 x[::2] torch 2.9.0+cu128 0.5 1.2.3"


def test_scrub_lane_names():
    assert ir.Scrubber(None, lanes=["lab-gpu-private"]).text("lane lab-gpu-private queued") == "lane <lane> queued"


# ---------------------------------------------------------------------------------------------- the link
def test_url_cut(failed):
    prj, j = failed
    r = ir.build(prj, j.id)
    assert r["cut"]                                                  # 150 log lines do not fit in a link
    q = r["url"].split("?", 1)[1]
    title, body = (unquote(x.split("=", 1)[1]) for x in q.split("&"))
    assert title == r["title"] and r["url"].startswith(ir.new_issue_base() + "?title=")
    assert len(q.split("&body=")[1]) <= ir.URL_BODY_CHARS
    assert body.rstrip().endswith(f"**{ir.CUT_NOTE}.**")
    assert body.count("```") % 2 == 0                               # an open code block closed before the note
    assert body.startswith("### What happened")
    short, cut = ir.cut_body("### Error\n\nshort")
    assert not cut and short == "### Error\n\nshort"


def test_cut_matches_the_page():
    """web/issuereport.js cutBody cuts as cut_body does (node, when it is installed)."""
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    body = "### A\n\n```text\n" + "\n".join(f"line {i} with é ünïcode / & ? = {i * 7}" for i in range(600)) + "\n```\n### B\n"
    js = os.path.join(os.path.dirname(ir.__file__), "web", "issuereport.js")
    out = subprocess.run([node, "-e", f"const m = require({json.dumps(js)}); process.stdout.write(JSON.stringify(m.cutBody("
                          f"{json.dumps(body)}, {ir.URL_BODY_CHARS})))"], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    want, cut = ir.cut_body(body)
    assert got == {"text": want, "cut": cut} and cut


def test_api_and_cli(failed, capsys):
    prj, j = failed
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.issuereport_api import router
    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    d = c.get("/api/project/issuereport", params={"job": j.name, "browser": "Mozilla/5.0 (X11; Linux x86_64)"}).json()
    assert d["title"].startswith("Refine3D failed") and "- Browser: Mozilla/5.0" in d["body"]
    assert d["private"] is ir.UPSTREAM_PRIVATE and d["new_issue"].endswith("/issues/new")
    assert c.get("/api/project/issuereport", params={"job": "999"}).status_code == 404
    assert ir.cli([prj.root, str(j.id)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Refine3D failed") and prj.root not in out


def test_finished_job_report(failed):
    prj, _ = failed
    j = prj.job(1)                                                   # the finished Extract, no log
    r = ir.build(prj, j.id)
    assert r["title"].startswith("Extract (finished)") and "The job did not fail" in r["body"]


def test_real_run_log_failure(tmp_path):
    """A failure written by project.run_log itself (its FAILED line and traceback) is read back."""
    from celeris.project import run_log
    prj = Project(str(tmp_path / "p"), sync_maps=False)
    j = prj.new_job("Sharpen", {}, label="")

    def deep():
        raise ValueError("no half maps in this job")
    with pytest.raises(ValueError):
        with run_log([j], log=lambda *a: None) as lg:
            lg("working")
            deep()
    prj.set_status(j, "failed", {"error": "ValueError: no half maps in this job"})
    r = ir.build(prj, j.id)
    assert r["title"] == "Sharpen failed: ValueError: no half maps in this job"
    assert ", in deep" in r["body"] and "In Celeris code" not in r["body"]     # (deep is not Celeris code)
    assert ir.celeris_frame(['  File "/x/celeris/engine.py", line 5, in run', "    go()",
                             '  File "/x/site-packages/torch/a.py", line 9, in f']) == dict(
        file="celeris/engine.py", line=5, function="run", code="go()")
    # a checkout at .../celeris/celeris/ (the CI runner's workspace): its tests are not Celeris code, its package is
    assert ir.celeris_frame(['  File "/w/celeris/celeris/tests/test_issue_report.py", line 272, in deep', "    x()"]) is None
    assert ir.celeris_frame(['  File "/w/celeris/celeris/celeris/engine.py", line 5, in run', "    go()",
                             '  File "/w/celeris/celeris/tests/test_x.py", line 3, in deep', "    y()"])["file"] == "celeris/engine.py"
    assert ir.celeris_frame(['  File "C:\\Users\\u\\celeris\\celeris\\project.py", line 2, in run'])["file"] == "celeris/project.py"
    assert "working" in r["body"] and "Traceback (most recent call last):" in r["body"]


def test_scrub_secret_containers_nested_json_authorization_and_queries():
    """Every secret disappears: whole container values under a secret key, secrets inside serialized JSON held in a
    string (escaped quotes), Authorization in headers and dumps (any scheme, any length), URL queries with
    percent-encoded names and values holding punctuation."""
    import json
    s = ir.Scrubber(None)
    inner = json.dumps({"api_key": "INNERSECRET1", "n": 1})
    cases = [
        ('{"api_key":["FIRSTSECRET","SECONDSECRET"],"box":1}', ["FIRSTSECRET", "SECONDSECRET"]),
        ('{"api_key":{"primary":"PRIMARYSECRET","x":[1,"ALSOSECRET"]},"box":1}', ["PRIMARYSECRET", "ALSOSECRET"]),
        (str({"password": ("TUPLESECRET1", "TUPLESECRET2"), "box": 1}), ["TUPLESECRET1", "TUPLESECRET2"]),
        (json.dumps({"payload": inner, "box": 1}), ["INNERSECRET1"]),
        (json.dumps({"outer": json.dumps({"payload": inner})}), ["INNERSECRET1"]),
        (str({"Authorization": "Basic dXNlcjpwYXNz"}), ["dXNlcjpwYXNz"]),
        (str({"Authorization": "Token TOKENVALUE123"}), ["TOKENVALUE123"]),
        (json.dumps({"headers": {"Authorization": "Bearer BEARERVALUE9"}}), ["BEARERVALUE9"]),
        ("Authorization: Basic dTpw", ["dTpw"]),
        ("authorization: Token abc", ["abc"]),
        ("HTTP_AUTHORIZATION=Bearer SHORT1 next", ["SHORT1"]),
        ("GET https://h.example/x?api%5Fkey=QUERYSECRET&ok=1 200", ["QUERYSECRET"]),
        ("see https://h.example/x?token=abc,DEFSECRET&x=1", ["abc,DEFSECRET", "DEFSECRET"]),
        ("url /x?a=1&access%2Dkey=K%26EY;SECRET#frag", ["K%26EY", "SECRET"]),
        ("token=abc,DEFSECRET2 rest", ["DEFSECRET2"]),
    ]
    for text, secrets in cases:
        out = s.text(text)
        for sec in secrets:
            assert sec not in out, (text, out)
        assert "<hidden>" in out, (text, out)
    assert s.text("GET https://h.example/x?api%5Fkey=QUERYSECRET&ok=1 200").endswith("&ok=1 200")
    assert s.text('{"api_key":["A1","B2"],"box":1}') == '{"api_key":<hidden>,"box":1}'
    assert s.text("Authorization: Bearer abcdefghijkl123") == "Authorization: Bearer <hidden>"
