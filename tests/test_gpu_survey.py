# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The GPUs of a cluster lane (lanes.survey_*, cluster.probe / node_gpus): each scheduler's node list read by its parser
(the stand-ins in tests/fake_sched answer sinfo, lshosts / lsload / bhosts / bqueues / bmgroup, pbsnodes, qhost), the
survey kept with the lane through a save that omits it, a Test job's nvidia-smi (tests/fake_gpu's shim) merged over the
scheduler's list (LSF that counts no GPUs), the node using every GPU the cluster was asked for, the dashboard's
endpoints, docs/clusters.md naming what exists, and the Add a cluster form in a browser (when python playwright is
found: CELERIS_PLAYWRIGHT_PYTHON) neither growing the window nor jumping. CPU, ~20 s (one fake cluster job: the lane
Test) + ~60 s for the browser check.

    CELERIS_DEVICE=cpu pytest -q tests/test_gpu_survey.py
"""
import json
import os
import re
import sqlite3
import sys
import time

import pytest

from celeris import cluster, lanes, scheduler, uimeta
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_sched")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SCHED_DIR", str(tmp_path / "sched"))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.2")
    monkeypatch.delenv("FAKE_SCHED_KILL", raising=False)
    monkeypatch.delenv("FAKE_SCHED_NO_GPUS", raising=False)
    monkeypatch.setattr(cluster, "GRACE_S", 2.0)
    monkeypatch.setattr(cluster, "PUBLISH_S", 1.0)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    cluster._asked.clear()
    cluster._seen.clear()
    for k in list(lanes.Shell._open):
        lanes.Shell.drop(k)


def _lane(kind="slurm", name="fake", **kw):
    return dict(dict(name=name, kind=kind, queue="gpu", account="", gpus=1, cpus=1, mem_gb=2, time="00:10:00",
                     python=sys.executable, poll_s=5,
                     setup=f"export PYTHONPATH={REPO}\nexport CELERIS_DEVICE=cpu"), **kw)


def _summary(p, name):
    return lanes.survey_summary(lanes.get(p, name))


# ------------------------------------------------------------------------------------------------- the parsers
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_slurm_survey_reads_gres_per_partition(tmp_path):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    s = lanes.survey_scheduler(p, "fake")
    assert s["surveyed"] and not s["error"] and s["nodes"] == 3          # -p gpu: not cpu01
    lab = {g["label"]: g for g in s["groups"]}
    assert lab["4x rtx4500ada"]["hosts"] == ["node01"] and lab["4x a5000"]["nodes"] == 1
    assert lab["4x 2080ti + 1x titan"]["n_gpus"] == 5 and lab["4x 2080ti + 1x titan"]["down"] == 1
    assert s["max_per_node"] == 5
    rec = lanes.get(p, "fake")["gpu_survey"]["scheduler"]
    assert rec["command"].startswith("sinfo -N -h") and "-p gpu" in rec["command"]
    lanes.save(p, _lane(queue=""))                       # no partition: every node
    assert lanes.survey_scheduler(p, "fake")["nodes"] == 4


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_lsf_survey_reads_models_memory_and_the_queues_hosts(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", queue="cryosparc"))
    s = lanes.survey_scheduler(p, "fake")
    by = {h: g for g in s["groups"] for h in g["hosts"]}
    assert set(by) == {"gpunode1", "gpunode6", "gpunode9"}            # gpu_hosts/ + gpunode6, not login1
    assert by["gpunode1"]["label"] == "4x RTX4500Ada 24 GB" and by["gpunode9"]["label"] == "2x RTXA5000 24 GB"
    assert by["gpunode6"]["label"] == "no GPU" and s["max_per_node"] == 4
    monkeypatch.setenv("FAKE_SCHED_NO_GPUS", "1")        # LSF that counts no GPUs: hosts, none known
    s = lanes.survey_scheduler(p, "fake")
    assert s["nodes"] == 3 and s["max_per_node"] is None and s["text"] == ""
    assert [g["label"] for g in s["groups"]] == ["GPUs not reported"]      # unknown, not "no GPU"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_pbs_and_sge_surveys(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("pbs", name="pbs", queue="gpu"))
    s = lanes.survey_scheduler(p, "pbs")
    lab = {g["label"]: g for g in s["groups"]}
    assert lab["4x a100_80gb 80 GB"]["hosts"] == ["pnode01"]          # Qlist gpu
    assert lab["2x Tesla K80 11 GB"]["hosts"] == ["pnode02"]          # Torque gpu_status, no Qlist: kept
    assert "pnode03" not in json.dumps(s)                              # Qlist cpu
    monkeypatch.setenv("FAKE_SCHED_FLAVOR", "sge")
    lanes.save(p, _lane("sge", name="sge", queue="gpu.q"))
    s = lanes.survey_scheduler(p, "sge")
    assert {g["label"]: g["hosts"] for g in s["groups"]} == {"4 GPUs": ["snode01"], "2 GPUs": ["snode02"]}
    assert [g["down"] for g in s["groups"]] == [0, 1]                  # LOAD "-": not reachable


def test_parsers_on_their_own():
    n = lanes.parse_survey_slurm("a|p|gpu:a100_80gb:8(S:0-1),tmp:100|mix|1|1\nb|p|(null)|idle|1|1")
    assert len(n[0]["gpus"]) == 8 and n[0]["gpus"][0]["memory_gb"] == 80 and n[1]["gpus"] == []
    assert lanes.node_label(lanes.parse_survey_slurm("x|p|gpu:3|idle")[0]["gpus"]) == "3 GPUs"
    assert lanes.short_gpu_name("NVIDIA GeForce RTX 2080 Ti") == "RTX 2080 Ti"
    assert lanes.short_gpu_name("NVIDIA RTX 4500 Ada Generation") == "RTX 4500 Ada"
    assert lanes._gb("24564") == pytest.approx(23.99, abs=0.01) and lanes._gb("15.7G") == 15.7
    assert lanes._lsf_queue_hosts("QUEUE: q\nHOSTS:  all\n", "") is None


def test_survey_runs_where_the_lanes_commands_run():
    ln = lanes.normalize(_lane("lsf", status="ssh login-node \"bjobs -a -noheader {ids_sp}\""))
    cmd = lanes.survey_command(ln)
    assert cmd.startswith("ssh login-node '") and "lshosts -gpu -w" in cmd and "bqueues -l gpu" in cmd
    assert lanes.survey_command(lanes.normalize(_lane("custom", submit="x {script}"))) == ""


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_survey_kept_when_the_editor_saves_again(tmp_path):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    lanes.survey_scheduler(p, "fake")
    lanes.save(p, _lane(cpus=4))                          # the editor sends no gpu_survey
    assert lanes.get(p, "fake")["gpu_survey"]["scheduler"]["nodes"] and lanes.get(p, "fake")["cpus"] == 4
    lanes.avoid_host(p, "fake", "node02")
    assert lanes.get(p, "fake")["gpu_survey"]["scheduler"]["nodes"]
    lanes.save(p, _lane(name="renamed"), old_name="fake")
    assert lanes.get(p, "renamed")["gpu_survey"]["scheduler"]["nodes"]


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_a_test_jobs_nvidia_smi_over_the_schedulers_list(tmp_path, monkeypatch):
    """LSF that counts no GPUs: the node a Test job ran on gets its nvidia-smi GPUs; a Slurm job that sees only its own
    GPU never makes a node smaller than its gres."""
    p = Project(str(tmp_path / "prj"))
    monkeypatch.setenv("FAKE_SCHED_NO_GPUS", "1")
    lanes.save(p, _lane("lsf", queue="cryosparc"))
    lanes.survey_scheduler(p, "fake")
    res = dict(host="gpunode6.cluster", time=time.time(), env=dict(CUDA_VISIBLE_DEVICES="2"),
               gpu_list=[dict(index=i, name="NVIDIA GeForce RTX 2080 Ti", memory_gb=11.0, driver="550.54")
                         for i in range(4)] + [dict(index=4, name="NVIDIA TITAN RTX", memory_gb=24.0, driver="550.54")])
    s = lanes.record_job_survey(p, "fake", res)
    assert s["max_per_node"] == 5 and s["job_hosts"] == ["gpunode6"]
    assert s["text"] == "4x RTX 2080 Ti 11 GB + 1x TITAN RTX 24 GB (1)"
    assert lanes.record_job_survey(p, "not-saved", res) is None
    lanes.save(p, _lane(name="sl"))
    lanes.survey_scheduler(p, "sl")
    s = lanes.record_job_survey(p, "sl", dict(host="node02", gpu_list=[dict(name="NVIDIA RTX A5000", memory_gb=24.0)]))
    g = next(g for g in s["groups"] if "node02" in g["hosts"])
    assert g["label"] == "4x RTX A5000 24 GB"


# ------------------------------------------------------------------------------------------------- the node's GPUs
def test_node_uses_every_gpu_the_cluster_was_asked_for():
    assert cluster.node_gpus("TemplateMatch", "auto", 4) == "any:4"
    assert cluster.node_gpus("Refine3D", "0,2", 2) == "any:2"
    assert cluster.node_gpus("Refine3D", "0,2", 1) == "auto"               # named here: nothing there
    assert cluster.node_gpus("Refine3D", "auto", None) == "auto"
    assert cluster.node_gpus("Refine3D", "all", 1) == "all"
    one = scheduler.ONE_GPU[0]
    assert cluster.node_gpus(one, "auto", 4) == "auto" and cluster.node_gpus(one, "1", 4) == "auto"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_submission_records_the_gpus_asked_and_the_node_uses_them(tmp_path):
    """A job asking the cluster for 3 GPUs: the script asks for 3, and on the node (its catalog copy, published back)
    its gpus setting is any:3 - whatever it named on this machine, which keeps its own value."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(gpus=0))
    j = p.new_job("MaskCreate", dict(gpus="1"), [], "x")      # (no map: it fails on the node, after the gpus step)
    p.update_params(j, lane=dict(name="fake", gpus=3))
    p.set_status(j, "queued")
    cluster.submit(p, j.id, log=lambda *a: None)
    assert p.job(j.id).params["cluster_gpus"] == 3
    assert "#SBATCH --gres=gpu:3" in open(p.job(j.id).file(f"j{j.id:03d}_submit.sh"), encoding="utf-8").read()
    d = cluster.cluster_dir(p.job(j.id))
    t0 = time.time()
    while not os.path.exists(os.path.join(d, "exit.json")) and time.time() - t0 < 120:
        time.sleep(0.3)
    c = sqlite3.connect(os.path.join(d, "progress.db"))
    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    c.close()
    assert prm["gpus"] == "any:3"
    cluster.poll(p, force=True, log=lambda *a: None)
    assert p.job(j.id).params["gpus"] == "1"           # this machine's own value stays (cluster.KEEP)


# ------------------------------------------------------------------------------------------------- lane Test, pages
@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_lane_test_adds_its_nodes_gpus(tmp_path, monkeypatch):
    smi = tmp_path / "smi"
    smi.mkdir()
    os.symlink(os.path.join(HERE, "fake_gpu", "nvidia-smi"), smi / "nvidia-smi")
    state = tmp_path / "smi.json"
    state.write_text(json.dumps(dict(gpus=[{"index": i, "name": "NVIDIA RTX A5000", "memory.total": 24564,
                                            "driver_version": "550.54"} for i in range(4)], L="GPU 0: NVIDIA RTX A5000")), encoding="utf-8")
    monkeypatch.setenv("FAKE_SMI_FILE", str(state))
    monkeypatch.setenv("PATH", str(smi) + os.pathsep + os.environ["PATH"])
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    tid = cluster.test_lane(p, lanes.get(p, "fake"))
    t0 = time.time()
    while time.time() - t0 < 120:
        st = cluster.test_state(p, tid)
        if st["state"] in ("finished", "failed"):
            break
        time.sleep(0.4)
    assert st["state"] == "finished", st
    assert [g["memory_gb"] for g in st["result"]["gpu_list"]] == [24.0] * 4
    assert st["result"]["gpu_list"][0]["driver"] == "550.54"
    import socket
    host = socket.gethostname().split(".")[0]
    assert st["survey"]["job_hosts"] == [host] and st["survey"]["max_per_node"] == 4
    assert _summary(p, "fake")["text"] == "4x RTX A5000 24 GB (1)"


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_dashboard_endpoints(tmp_path):
    from fastapi.testclient import TestClient

    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    d = c.get("/api/project/lanes").json()
    assert d["one_gpu"] == list(scheduler.ONE_GPU) and d["lanes"][0]["gpu_summary"]["surveyed"] is False
    r = c.post("/api/project/lanes/survey", json=dict(name="fake")).json()["survey"]
    assert r["max_per_node"] == 5
    assert c.get("/api/project/lanes").json()["lanes"][0]["gpu_summary"]["max_per_node"] == 5
    assert c.post("/api/project/lanes/survey", json=dict(name="nope")).status_code == 400


def test_clusters_guide_names_what_exists():
    with open(os.path.join(REPO, "docs", "clusters.md"), encoding="utf-8") as f:
        md = f.read()
    for k in ("gpus", "gpu_survey"):
        assert uimeta.LANE_FIELDS[k]["label"] in md, k
    assert "**Survey GPUs**" in md and "`gpu_survey`" in md
    one = re.search(r"use one GPU: (.*?), which ask for 1", md, re.S).group(1)
    assert {x.strip() for x in re.split(r",\s*", one.replace("\n", " "))} == set(scheduler.ONE_GPU)
    js = open(os.path.join(REPO, "celeris", "web", "compute.js"), encoding="utf-8").read()
    assert "Survey GPUs" in js and "/api/project/lanes/survey" in js


CLUSTER_FORM_PAGE = r'''
import sys
from playwright.sync_api import sync_playwright
url = sys.argv[1]
SIZES = """() => { const m = document.querySelector('#main'), f = document.querySelector('#lnedit .lnform');
  const end = f.getBoundingClientRect().bottom - m.getBoundingClientRect().top + m.scrollTop;
  return {doc: document.documentElement.scrollHeight, view: innerHeight, y: scrollY, top: m.scrollTop,
          form: Math.round(f.getBoundingClientRect().top), mtop: Math.round(m.getBoundingClientRect().top),
          tail: m.scrollHeight - end}; }"""
done = []
with sync_playwright() as p:
    for name in ("chromium", "firefox"):
        try:
            b = getattr(p, name).launch()
        except Exception as e:                       # (a browser playwright has not installed here)
            print("no", name, str(e).splitlines()[0])
            continue
        for theme in ("dark", "light"):
            pg = b.new_page(viewport={"width": 1300, "height": 800}, color_scheme=theme)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(url + "/project")
            pg.wait_for_selector("#main")
            for _ in range(6):                               # (the first page's own render can still replace it: again)
                pg.evaluate("() => computePage()")
                try:
                    pg.wait_for_selector("#lnadd", timeout=5000)
                    break
                except Exception:
                    pass
            pg.click("#lnadd")
            pg.wait_for_selector("#lnedit .lnform")
            pg.wait_for_function("() => !/measuring/.test(document.querySelector('#csstore').textContent)", timeout=30000)
            pg.wait_for_timeout(1500)                     # (the smooth scroll to the form ends)
            first = pg.evaluate(SIZES)
            where = f"{name} {theme}: {first}"
            assert first["doc"] <= first["view"] + 1, "the window scrolls (phantom height below the page): " + where
            assert first["y"] == 0, where
            assert first["tail"] < 150, "empty space below the form: " + where
            assert abs(first["form"] - first["mtop"]) <= 2, "the form is not brought to the top: " + where
            for _ in range(4):                               # 3 s resources, 4 s job list polls
                pg.wait_for_timeout(3500)
                now = pg.evaluate(SIZES)
                assert (now["y"], now["top"], now["form"]) == (first["y"], first["top"], first["form"]), f"moved on its own: {now} after {where}"
                assert now["doc"] <= now["view"] + 1, f"{now} after {where}"
            card = pg.locator(".lekind:has(input[value=lsf])")
            card.scroll_into_view_if_needed()
            pg.wait_for_timeout(300)
            first = pg.evaluate(SIZES)
            card.click()                                     # a scheduler chosen: its hidden radio takes the focus
            pg.wait_for_timeout(300)
            now = pg.evaluate(SIZES)
            assert pg.evaluate("() => document.querySelector('input[name=le_kind]:checked').value") == "lsf"
            assert (now["y"], now["top"], now["form"]) == (first["y"], first["top"], first["form"]), f"jumped on a click: {now} after {where}"
            pg.set_viewport_size({"width": 1000, "height": 480})          # a short window: Edit by the keyboard
            pg.click("#lecancel")
            pg.focus("[data-edit=fake]")
            pg.keyboard.press("Enter")
            pg.wait_for_selector("#lnedit .lnform")
            pg.wait_for_timeout(1500)
            seen = pg.evaluate("""() => { const a = document.activeElement, r = a.getBoundingClientRect(),
              m = document.querySelector('#main').getBoundingClientRect();
              return {id: a.id, top: r.top, bottom: r.bottom, mtop: m.top, mbottom: m.bottom, y: scrollY}; }""")
            assert seen["id"] == "le_queue" and seen["y"] == 0, f"{name} {theme}: {seen}"
            assert seen["mtop"] <= seen["top"] and seen["bottom"] <= seen["mbottom"], f"focused field out of view: {name} {theme}: {seen}"
            pg.set_viewport_size({"width": 800, "height": 800})          # a narrow window: the top bar is sticky (layout.css)
            pg.click("#lecancel")
            pg.click("#lnadd")
            pg.wait_for_selector("#lnedit .lnform")
            pg.wait_for_timeout(1500)
            narrow = pg.evaluate("""() => { const h = document.querySelector('header.top').getBoundingClientRect(),
              t = document.querySelector('#lnedit .lnform h2').getBoundingClientRect();
              return {hbottom: h.bottom, ttop: t.top, tbottom: t.bottom, view: innerHeight}; }""")
            clear = max(narrow["hbottom"], 0)                # (the bar's bottom while it is in the window)
            assert clear <= narrow["ttop"] and narrow["tbottom"] <= narrow["view"], f"form title under the top bar: {name} {theme}: {narrow}"
            assert narrow["ttop"] <= clear + 80, f"the form is not brought to the top (narrow): {name} {theme}: {narrow}"
            assert not errs, errs
            pg.close()
            done.append(f"{name} {theme}")
        b.close()
assert done
print("form ok", done)
'''


@pytest.mark.skipif(sys.platform == "win32", reason="cluster lanes are not offered on Windows (docs/portability.md)")
def test_cluster_form_page_neither_grows_nor_jumps(tmp_path):
    """Project > Compute & storage > Add a cluster in a browser (both themes; chromium and firefox when playwright has
    them): the window never scrolls - the page's own scroller holds the form, with no empty space under it -, and nothing
    moves while the page polls or when a scheduler is chosen; Edit (by the keyboard, in a short window) brings the
    field it focuses into view; in a narrow window (a sticky top bar) Add a cluster brings the form's title below the
    bar. The scheduler cards' hidden radios were positioned against the page's frame, not their card: they sat below the
    window, made it scroll, and the focus pulled it there."""
    import socket
    import subprocess
    import urllib.request
    py = os.environ.get("CELERIS_PLAYWRIGHT_PYTHON") or sys.executable
    if subprocess.run([py, "-c", "import playwright.sync_api"], capture_output=True).returncode != 0:
        pytest.skip("needs python playwright (CELERIS_PLAYWRIGHT_PYTHON)")
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())                                   # (a cluster to Edit)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = dict(os.environ, CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = open(tmp_path / "dashboard.log", "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", p.root,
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
        script.write_text(CLUSTER_FORM_PAGE, encoding="utf-8")
        r = subprocess.run([py, str(script), url], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and "form ok" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    finally:
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
