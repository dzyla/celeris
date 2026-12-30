# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project storage (storage.py, storage_api.py, web/storage.js): sizes by kind and per job add up to the files on disk,
the measurement runs on a thread and is only read by GET, purge frees a rebuildable job's heavy files and flags it,
the dashboard's caches are cleared and nothing else, failed / stopped jobs move to Trash/ unless used or running, and a
data folder linked into another project is shown, never followed into. CPU only, a few seconds; the page check runs
when a python with playwright is found (CELERIS_PLAYWRIGHT_PYTHON, CELERIS_CHROMIUM as in test_dashboard_keep.py).

    pytest -q tests/test_storage.py
"""
import os
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from celeris import storage
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _file(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * n)
    return n


def build(base):
    """A project of known file sizes. Returns (project, {name: job}, {kind: bytes written})."""
    prj = Project(os.path.join(base, "prj"))
    want = dict.fromkeys(storage.KINDS, 0)
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(movies=imp.id, apix=1.0), [imp], "syn")
    for i in range(3):
        want["micrographs"] += _file(os.path.join(mc.data_path, "Micrographs", f"m{i}.mrc"), 100_000)
        want["caches"] += _file(os.path.join(mc.data_path, "Preview", f"m{i}.png"), 3_000)
        want["other"] += _file(os.path.join(mc.data_path, "Stats", f"m{i}.json"), 500)
    want["logs"] += _file(os.path.join(mc.path, "run.log"), 700)
    ex = prj.new_job("Extract", dict(picks=mc.id), [mc], "syn")
    want["particles"] += _file(os.path.join(ex.data_path, "Particles", "m0.mrcs"), 250_000)
    want["particles"] += _file(os.path.join(ex.data_path, "Particles", "m1.mrcs"), 150_000)
    want["caches"] += _file(os.path.join(ex.data_path, "snapshots", "v.json"), 4_000)
    rf = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "r")
    want["maps"] += _file(os.path.join(rf.path, "maps", "map.mrc"), 80_000)
    want["caches"] += _file(os.path.join(rf.data_path, "volumes", "map_x.bin"), 20_000)
    bad = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "failed")
    want["maps"] += _file(os.path.join(bad.path, "maps", "it001.mrc"), 30_000)
    used = prj.new_job("Class2D", dict(particles=ex.id), [ex], "failedused")
    want["other"] += _file(os.path.join(used.path, "x.npz"), 1_000)
    child = prj.new_job("Select", dict(particles=used.id), [used], "child")
    run = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "running")
    want["caches"] += _file(os.path.join(run.data_path, "snapshots", "s.json"), 2_000)
    # a data folder linked from another project: shown, measured, never purged / cleared through
    other = Project(os.path.join(base, "otherprj"))
    oj = other.new_job("Extract", {}, [], "theirs")
    _file(os.path.join(oj.data_path, "Particles", "t.mrcs"), 60_000)
    _file(os.path.join(oj.data_path, "Preview", "t.png"), 5_000)
    ln = prj.new_job("Extract", dict(picks=mc.id), [mc], "linked")
    os.makedirs(os.path.dirname(ln.data_path), exist_ok=True)
    os.symlink(oj.data_path, ln.data_path)
    want["particles"] += 60_000
    want["caches"] += 5_000
    # a link inside a job folder (ExportParticles links its stacks there): not followed, not counted twice
    os.symlink(os.path.join(ex.data_path, "Particles"), os.path.join(ex.path, "stacks"))
    for j in (imp, mc, ex, rf, child, ln):
        prj.set_status(j, "finished", {})
    prj.set_status(bad, "failed", {})
    prj.set_status(used, "cancelled", {})
    prj.set_status(run, "running", {})                 # this process: is_running
    jobs = {n: prj.job(j.id) for n, j in dict(imp=imp, mc=mc, ex=ex, rf=rf, bad=bad, used=used, child=child,
                                                run=run, ln=ln, oj=oj).items() if n != "oj"}
    jobs["oj"] = oj
    return prj, jobs, want


def _walked(path):
    n = 0
    for dp, dns, fs in os.walk(path):
        for f in fs:
            p = os.path.join(dp, f)
            if not os.path.islink(p):
                n += os.lstat(p).st_size
    return n


def test_sizes_add_up(tmp_path):
    prj, J, want = build(str(tmp_path))
    assert storage.state(prj.root)["status"] in ("idle", "done", "failed", "measuring")
    st = storage.measure(prj, wait=True)
    assert st["status"] == "done", st
    R = st["result"]
    for k in ("micrographs", "particles", "maps", "caches", "logs"):
        assert R["kinds"][k] == want[k], (k, R["kinds"][k], want[k])
    assert R["total"] == sum(R["kinds"].values())
    # everything under the project's folder, once (the link inside the Extract job not followed), plus the data
    # folder linked from the other project
    assert R["total"] == _walked(prj.root) + 65_000
    by = {j["name"]: j for j in R["jobs"]}
    assert sum(j["bytes"] for j in R["jobs"]) + R["outside_jobs"] + R["trash"] == R["total"]
    mc, ex = by[J["mc"].name], by[J["ex"].name]
    # the running Refine3D reads the Extract's stacks (and through it the micrographs): Project.purge refuses both,
    # and the card says so (it offered them before, then the purge failed)
    for x in (mc, ex):
        assert not x["purge_ok"] and x["purgeable"] == 0 and "reads its files" in x["purge_why"], x["purge_why"]
    assert mc["heavy"] == 300_000 and mc["caches"] == 9_000 and ex["heavy"] == 400_000
    assert set(ex["used_by"]) >= {J["rf"].name, J["bad"].name}
    assert not by[J["rf"].name]["purge_ok"] and by[J["rf"].name]["purge_why"]
    assert by[J["bad"].name]["deletable"] and not by[J["used"].name]["deletable"]
    assert not by[J["run"].name]["deletable"]
    lk = [x for x in R["linked"] if x["job"] == J["ln"].name]
    assert lk and lk[0]["what"] == "data folder" and os.path.samefile(lk[0]["other_project"], J["oj"].root)
    assert R["disk"] and R["disk"]["free"] > 0
    # a second measurement reads only changed folders and gives the same numbers
    R2 = storage.measure(prj, wait=True)["result"]
    assert R2["kinds"] == R["kinds"]
    prj.set_status(J["run"], "failed", {})                  # nothing running reads them: purgeable
    by = {j["name"]: j for j in storage.measure(prj, wait=True)["result"]["jobs"]}
    mc, ex = by[J["mc"].name], by[J["ex"].name]
    assert mc["purge_ok"] and mc["purgeable"] == 300_000 and ex["purge_ok"] and ex["purgeable"] == 400_000


def test_purge_frees_and_flags(tmp_path):
    prj, J, _ = build(str(tmp_path))
    out = storage.purge(prj, [J["ex"].id])
    assert "running or queued" in out[0]["error"]          # a running Refine3D reads its stacks
    assert os.listdir(os.path.join(J["ex"].data_path, "Particles"))
    prj.set_status(J["run"], "failed", {})
    before = storage.measure(prj, wait=True)["result"]
    out = storage.purge(prj, [J["ex"].id, J["rf"].id, J["ln"].id, J["run"].id])
    by = {x["job"]: x for x in out}
    assert by[J["ex"].name]["freed"] == 400_000
    assert "cannot be purged" in by[J["rf"].name]["error"]
    assert "another project" in by[J["ln"].name]["error"]
    assert "error" in by[J["run"].name]
    assert prj.job(J["ex"].id).params.get("purged")
    assert not os.listdir(os.path.join(J["ex"].data_path, "Particles"))
    assert os.path.exists(os.path.join(J["oj"].data_path, "Particles", "t.mrcs"))     # the other project's: kept
    assert os.path.exists(os.path.join(J["ex"].data_path, "snapshots", "v.json"))     # only the heavy files
    after = storage.measure(prj, wait=True)["result"]
    assert 400_000 - 20_000 < before["total"] - after["total"] <= 400_000     # (what it also wrote - "purged" in job.json, a page or two of the catalog - is small)
    e = next(j for j in after["jobs"] if j["name"] == J["ex"].name)
    assert e["purged"] and not e["purge_ok"] and e["purgeable"] == 0


def test_caches_cleared_and_nothing_else(tmp_path):
    prj, J, want = build(str(tmp_path))
    before = storage.measure(prj, wait=True)["result"]
    out = storage.clear_caches(prj)
    assert out["bytes"] == want["caches"] - 2_000 - 5_000       # not the running job's, not the other project's
    sk = {x["job"]: x["why"] for x in out["skipped"]}
    assert J["run"].name in sk and J["ln"].name in sk
    assert os.path.exists(os.path.join(J["oj"].data_path, "Preview", "t.png"))
    after = storage.measure(prj, wait=True)["result"]
    assert after["kinds"]["caches"] == 7_000
    for k in ("micrographs", "particles", "maps", "logs"):
        assert after["kinds"][k] == before["kinds"][k]
    assert os.path.isdir(os.path.join(J["mc"].data_path, "Preview"))   # the folders stay (the preview worker's)


def test_delete_refuses_used_and_running(tmp_path):
    prj, J, _ = build(str(tmp_path))
    out = storage.delete(prj, [J["bad"].id, J["used"].id, J["run"].id, J["rf"].id])
    ok = [x for x in out if "trash" in x]
    assert len(ok) == 1 and ok[0]["trash"].startswith("Trash")
    assert prj.job(J["bad"].id).status == "deleted"
    errs = " | ".join(x.get("error", "") for x in out)
    assert "input of" in errs and "running" in errs and "only failed or stopped" in errs
    assert os.path.isdir(J["used"].path) and os.path.isdir(J["run"].path) and os.path.isdir(J["rf"].path)
    assert os.path.isdir(os.path.join(prj.root, ok[0]["trash"]))      # moved, not removed
    R = storage.measure(prj, wait=True)["result"]
    assert R["trash"] >= 30_000 and J["bad"].name not in {j["name"] for j in R["jobs"]}


def _until(fn, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_operation_progress_and_one_at_a_time(tmp_path, monkeypatch):
    """A purge on a thread (storage.start_op): its progress advances file by file to the totals listed first, a second
    clean-up of the project is refused while it runs, the result is kept, the sizes are measured again."""
    prj, J, _ = build(str(tmp_path))
    prj.set_status(J["run"], "failed", {})              # nothing running reads the micrographs now
    for i in range(3, 40):
        _file(os.path.join(J["mc"].data_path, "Micrographs", f"m{i}.mrc"), 10_000)
    total = 300_000 + 37 * 10_000
    seen = []
    gate = threading.Event()
    real = storage._Op.file

    def slow(self, path, nbytes, count=True):           # each file waits for the test to look at the progress
        real(self, path, nbytes, count)
        seen.append((self.st["files_done"], self.st["bytes_done"]))
        if len(seen) == 5:
            gate.wait(10)
    monkeypatch.setattr(storage._Op, "file", slow)
    st = storage.start_op(prj, "purge", [J["mc"].id])
    assert st["status"] in ("running", "done") and st["kind"] == "purge"
    _until(lambda: len(seen) >= 5)
    mid = storage.op_state(prj.root)
    assert mid["status"] == "running" and mid["files_total"] == 40 and mid["bytes_total"] == total
    assert mid["files_done"] == 5 and 0 < mid["bytes_done"] < total and mid["job"] == J["mc"].name and mid["current"]
    assert storage.state(prj.root)["op"]["status"] == "running"          # (what a page reloaded meanwhile reads)
    assert storage.ops_running() == 1
    with pytest.raises(storage.OpBusy):                  # one clean-up of a project at a time
        storage.start_op(prj, "caches", None)
    gate.set()
    end = _until(lambda: (lambda s: s if s["status"] != "running" else None)(storage.op_state(prj.root)))
    assert end["status"] == "done" and end["files_done"] == end["files_total"] == 40
    assert end["bytes_done"] == end["bytes_total"] == total and end["result"]["freed"] == total
    assert [f for f, _ in seen] == list(range(1, 41))     # advanced one file at a time
    assert prj.job(J["mc"].id).params.get("purged") and not os.listdir(os.path.join(J["mc"].data_path, "Micrographs"))
    assert storage.ops_running() == 0
    R = _until(lambda: (lambda s: s["result"] if s["status"] == "done" and s.get("finished", 0) >= end["finished"]
                        else None)(storage.state(prj.root)))
    mc = next(j for j in R["jobs"] if j["name"] == J["mc"].name)
    assert mc["purged"] and mc["kinds"]["micrographs"] == 0            # measured again after it


def test_operations_keep_the_safety_rules(tmp_path):
    """Through start_op the rules hold as in the plain calls: a purge refused while a running job reads the files
    (its files out of the totals: the bar ends full), caches of the running job and through a link into another
    project kept, a used job not moved to Trash; the refusals in the result and the errors."""
    prj, J, want = build(str(tmp_path))
    st = storage.start_op(prj, "purge", [J["mc"].id, J["ex"].id, J["ln"].id], wait=True)
    assert st["status"] == "done" and st["result"]["freed"] == 0 and st["n_errors"] == 3
    assert all("error" in x for x in st["result"]["results"])
    assert st["files_total"] == st["files_done"] == 0 and st["bytes_total"] == 0
    assert os.listdir(os.path.join(J["mc"].data_path, "Micrographs"))
    assert os.path.exists(os.path.join(J["oj"].data_path, "Particles", "t.mrcs"))
    st = storage.start_op(prj, "caches", None, wait=True)
    assert st["result"]["bytes"] == want["caches"] - 2_000 - 5_000 == st["bytes_done"] == st["bytes_total"]
    assert {x["job"] for x in st["result"]["skipped"]} >= {J["run"].name, J["ln"].name}
    assert os.path.exists(os.path.join(J["run"].data_path, "snapshots", "s.json"))
    assert os.path.exists(os.path.join(J["oj"].data_path, "Preview", "t.png"))
    storage.measure(prj, wait=True)
    st = storage.start_op(prj, "delete", [J["used"].id, J["bad"].id], wait=True)
    rs = {x["job"]: x for x in st["result"]["results"]}
    assert "input of" in rs[str(J["used"].id)]["error"] and rs[J["bad"].name]["trash"].startswith("Trash")
    assert prj.job(J["bad"].id).status == "deleted" and prj.job(J["used"].id).status == "cancelled"
    assert st["jobs_done"] == st["jobs_total"] == 2 and st["bytes_done"] == st["bytes_total"] >= 30_000
    with pytest.raises(ValueError):
        storage.start_op(prj, "everything", None)


def test_api(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, J, want = build(str(tmp_path))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    s = c.post("/api/project/storage/measure").json()
    for _ in range(200):
        if s["status"] != "measuring":
            break
        time.sleep(0.05)
        s = c.get("/api/project/storage").json()
    assert s["status"] == "done" and s["result"]["kinds"]["particles"] == want["particles"]
    r = c.post("/api/project/storage/purge", json={"jobs": [J["mc"].id]}).json()
    assert "running or queued" in r["results"][0]["error"]           # the running Refine3D reads through its Extract
    prj.set_status(J["run"], "finished", {})
    r = c.post("/api/project/storage/purge", json={"jobs": [J["mc"].id]}).json()
    assert r["freed"] == 300_000 and r["results"][0]["job"] == J["mc"].name
    assert c.post("/api/project/storage/purge", json={}).status_code == 400
    assert c.post("/api/project/storage/caches").status_code in (400, 422)        # no body: not "every job"
    assert c.post("/api/project/storage/caches", json={}).status_code == 400
    r = c.post("/api/project/storage/caches", json={"jobs": [J["rf"].id]}).json()
    assert r["bytes"] == 20_000 and os.path.exists(os.path.join(J["mc"].data_path, "Preview", "m0.png"))
    r = c.post("/api/project/storage/delete", json={"jobs": [J["used"].id]}).json()
    assert "input of" in r["results"][0]["error"]
    assert c.get("/web/storage.js").status_code == 200
    # the card's way: background true answers at once, GET carries the progress ("op") until it has ended
    assert c.post("/api/project/storage/caches", json={"jobs": None, "background": "yes"}).status_code == 400
    r = c.post("/api/project/storage/caches", json={"jobs": None, "background": True}).json()
    assert r["op"]["kind"] == "caches" and r["op"]["status"] in ("running", "done")
    for _ in range(400):
        op = c.get("/api/project/storage").json()["op"]
        if op["status"] != "running":
            break
        time.sleep(0.05)
    assert op["status"] == "done" and op["result"]["files"] > 0 and op["bytes_done"] == op["result"]["bytes"]


def _playwright():
    py = os.environ.get("CELERIS_PLAYWRIGHT_PYTHON") or sys.executable
    if not (py and os.path.exists(py)):
        return None
    return py if subprocess.run([py, "-c", "import playwright.sync_api"], capture_output=True).returncode == 0 else None


PAGE = r'''
import sys, json
from playwright.sync_api import sync_playwright
url, chromium, bad, ex = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
errs = []
with sync_playwright() as p:
    b = p.chromium.launch(**({"executable_path": chromium} if chromium else {}))
    pg = b.new_page(viewport={"width": 1300, "height": 900})
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url + "/project")
    # the first load ends by drawing the home page: computePage() called before that was drawn over (#stgjobs never
    # came when the machine was busy)
    pg.wait_for_function("() => typeof projectLoaded !== 'undefined' && projectLoaded && document.querySelector('#homeoverview')",
                         timeout=60000)
    pg.evaluate("() => computePage()")
    pg.wait_for_selector("#stgjobs", timeout=30000)
    assert "Micrographs" in pg.inner_text("#csstore"), pg.inner_text("#csstore")
    rows = pg.locator("#stgjobs tbody tr").count()
    assert rows >= 8, rows
    pg.click("#stgjobs th[data-k=name]")                  # sortable
    first = pg.inner_text("#stgjobs tbody tr:first-child td:nth-child(2)")
    assert first.startswith("001"), first
    pg.check(f".stgsel[data-id='{int(ex)}']")
    assert "Purge 1 job" in pg.inner_text("#stgpurge")
    pg.click("#stgpurge")
    pg.wait_for_selector("dialog.askdlg")
    txt = pg.inner_text("dialog.askdlg")
    assert "particle stacks" in txt and "rebuild" in txt, txt
    pg.click("dialog.askdlg button[value=no]")             # cancelled: nothing purged
    pg.click("#stgcache")
    pg.wait_for_selector("dialog.askdlg")
    assert "made again" in pg.inner_text("dialog.askdlg")
    pg.click("dialog.askdlg button[value=yes]")
    pg.wait_for_function("() => /Cleared \\d+ cache files/.test((document.querySelector('#stgopdone') || {}).textContent || '')", timeout=20000)
    pg.wait_for_function("() => !document.querySelector('#stgre').disabled", timeout=20000)   # the buttons back once it ended
    pg.check(f".stgdel[data-id='{int(bad)}']")
    pg.click("#stgdel")
    pg.wait_for_selector("dialog.askdlg")
    assert "Trash" in pg.inner_text("dialog.askdlg")
    pg.click("dialog.askdlg button[value=yes]")
    pg.wait_for_function("() => /Moved 1 of 1 job to Trash/.test((document.querySelector('#stgopdone') || {}).textContent || '')", timeout=20000)
    assert pg.locator(".stglink").count() == 1 and "another project" in pg.inner_text(".stglink")
    ok = pg.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    assert ok, "horizontal scroll"
    pg.set_viewport_size({"width": 390, "height": 800})
    assert pg.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1"), "phone: horizontal scroll"
    assert not errs, errs
    b.close()
print("page ok")
'''


def test_page_in_a_browser(tmp_path):
    py = _playwright()
    if py is None:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    chromium = os.environ.get("CELERIS_CHROMIUM", "")
    if chromium and not os.path.exists(chromium):
        pytest.skip(f"no chromium at {chromium}")
    prj, J, _ = build(str(tmp_path))
    prj.set_status(J["run"], "finished", {})            # the dashboard is another process: no job of this one runs
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "dashboard.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", prj.root,
                            "--workdir", str(tmp_path / "web")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "/api/project", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("the dashboard did not start: " + open(tmp_path / "dashboard.log", encoding="utf-8").read()[-2000:])
        script = tmp_path / "page.py"
        script.write_text(PAGE, encoding="utf-8")
        r = subprocess.run([py, str(script), url, chromium, str(J["bad"].id), str(J["ex"].id)],
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and "page ok" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
