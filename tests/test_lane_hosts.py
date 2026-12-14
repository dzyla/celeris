# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The nodes a cluster job may run on (lanes.py hosts, a lane default and a job's own resource): each scheduler's flag in
the built-in submit scripts (LSF -m, Slurm --nodelist / --exclude of the other surveyed nodes, PBS -l host, SGE -l h),
a script of one's own with {hosts}, what is refused (names, several on PBS, several on Slurm without a survey, a custom
script that places no nodes), a chosen node on the list of nodes left out (asked for all the same, with a warning),
the choice kept through change_lane / Run again / Restart, the survey's node list for the form, the dashboard's lane
preview and job list, MCP new_job / compute_lanes, and the form's arithmetic (web/nodepick.js, run with node). Submission through the fake
schedulers: tests/test_cluster.py. CPU, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_lane_hosts.py
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from celeris import lanes, scheduler
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
JS = os.path.join(REPO, "celeris", "web", "nodepick.js")
NODE = shutil.which("node")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "config"))


def _lane(kind="slurm", name="fake", **kw):
    return dict(dict(name=name, kind=kind, queue="gpu", account="", gpus=1, cpus=1, mem_gb=2, time="00:10:00",
                     python=sys.executable, poll_s=5), **kw)


SURVEY = dict(scheduler=dict(time=1.0, nodes=[
    dict(host="big1", state="idle", gpus=[dict(name="a5000", memory_gb=32.0)] * 4, partitions=["gpu"]),
    dict(host="big2", state="mix", gpus=[dict(name="a5000", memory_gb=32.0)] * 4, partitions=["gpu"]),
    dict(host="small1", state="idle", gpus=[dict(name="rtx4500", memory_gb=24.0)] * 2, partitions=["gpu"]),
    dict(host="small2", state="down*", gpus=[dict(name="rtx4500", memory_gb=24.0)] * 2, partitions=["gpu"])]))


def _script(lane):
    ln = lanes.validate(lane)
    return lanes.render(lanes.template_of(ln), lanes.values(ln, "python -m celeris.cluster run /p 7 --chain 7",
                                                            "celeris_p_007", "/p/jobs/007_x/j007_cluster.log",
                                                            "/p/jobs/007_x"))


# ------------------------------------------------------------------------------------------------- the flags
def test_each_scheduler_flag_in_its_script():
    assert '#BSUB -m "big1 big2"' in _script(_lane("lsf", hosts=["big1", "big2"]))
    assert "#BSUB -m" not in _script(_lane("lsf"))                       # any node: no line
    assert "#SBATCH --nodelist=big1\n" in _script(_lane(hosts="big1"))
    s = _script(_lane(hosts="big1 big2", gpu_survey=SURVEY))           # several: every other surveyed node left out
    assert "#SBATCH --exclude=small1,small2\n" in s and "--nodelist" not in s
    assert "#PBS -l select=1:ncpus=1:ngpus=1:mem=2gb:host=big1\n" in _script(_lane("pbs", hosts=["big1"], template=PBS_SELECT))
    assert "#$ -l h=big1|big2\n" in _script(_lane("sge", hosts=["big1", "big2"]))
    own = _lane("custom", template='#!/bin/bash\n#BSUB -m "{hosts_sp}"\necho "nodes: {hosts}"\n{command}\n',
                submit="mysub {script}", status="mystat {ids}", cancel="mykill {id}", hosts="n1,n2")
    s = _script(own)                                                    # a script of one's own places them itself
    assert '#BSUB -m "n1 n2"\necho "nodes: n1,n2"' in s
    s = _script(dict(own, hosts=[]))
    assert "#BSUB -m" not in s and 'echo "nodes: "' in s                # (a directive with an empty value: left out)
    s = _script(_lane("lsf", hosts=["a"], template=lanes.LSF.replace("#BSUB {extra}", '#BSUB {extra}\n#BSUB -m "{hosts_sp}"')))
    assert s.count('-m "a"') == 1                                       # (the script's own line: no second one)


def test_what_is_refused():
    assert lanes.validate(_lane(hosts=["node 1"]))["hosts"] == ["node", "1"]      # (a space separates names)
    for bad in (dict(hosts=["a;b"]), dict(hosts=['x"y']), dict(kind="pbs", hosts="a b"),
                dict(kind="custom", template="#!/bin/bash\n{command}\n", submit="s {script}", status="q", cancel="k {id}",
                     hosts=["a"])):
        with pytest.raises(lanes.LaneError, match="nodes"):
            lanes.validate(_lane(**bad))
    ok = lanes.validate(_lane(hosts=["a", "b"]))                        # Slurm, several, no survey yet: saved (the
    assert ok["hosts"] == ["a", "b"]                                    # dashboard surveys a saved lane) ...
    with pytest.raises(lanes.LaneError, match="Survey GPUs"):          # ... but no script without the node list
        _script(_lane(hosts=["a", "b"]))
    with pytest.raises(lanes.LaneError, match="not in the partition's node list"):
        _script(_lane(hosts=["big1", "elsewhere"], gpu_survey=SURVEY))
    with pytest.raises(lanes.LaneError, match="partition"):            # the survey is of another partition
        _script(_lane(hosts=["big1", "big2"], gpu_survey=SURVEY, queue="other"))
    assert lanes.parse_hosts(" a, b  a\nc ") == ["a", "b", "c"] and lanes.parse_hosts(None) == []


def test_job_resources_and_the_lane_default(tmp_path):
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", name="lsf"))
    lanes.save(p, _lane("lsf", name="big", hosts=["big1", "big2"]))
    lanes.save(p, _lane("pbs", name="pbs"))
    lanes.save(p, _lane(name="slurm"))
    assert lanes.get(p, "big")["hosts"] == ["big1", "big2"]
    assert lanes.job_lane(p, dict(name="lsf", hosts="big1 big2")) == dict(name="lsf", hosts=["big1", "big2"])
    assert lanes.job_lane(p, dict(name="lsf", hosts=[])) == dict(name="lsf")          # no default: nothing to undo
    assert lanes.job_lane(p, dict(name="big", hosts=[])) == dict(name="big", hosts=[])  # any node, over the default
    assert lanes.resolved(p, dict(name="big", hosts=[]))["hosts"] == []
    assert lanes.resolved(p, dict(name="big"))["hosts"] == ["big1", "big2"]
    for bad, why in ((dict(name="lsf", hosts=["a b;c"]), "not a node name"), (dict(name="pbs", hosts=["a", "b"]), "PBS"),
                     (dict(name="slurm", hosts=["a", "b"]), "Survey GPUs")):
        with pytest.raises(lanes.LaneError, match=why):
            lanes.job_lane(p, bad)
    lanes.save(p, dict(lanes.get(p, "slurm"), gpu_survey=SURVEY))
    assert lanes.job_lane(p, dict(name="slurm", hosts=["big1", "big2"]))["hosts"] == ["big1", "big2"]


def test_chosen_nodes_left_out_are_not_asked_for_while_others_remain(tmp_path):
    """A chosen node on the lane's list of nodes left out (a job sat there without starting) is taken out of the
    chosen ones while another chosen node remains (the stuck-node guard was ignored for pinned jobs); when
    every chosen node is on the list they are asked for all the same, with a warning."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    lanes.avoid_host(p, "fake", "big1", why="stuck")
    lanes.avoid_host(p, "fake", "small1", why="stuck")
    ln = lanes.resolved(p, dict(name="fake", hosts=["big1", "big2"]))
    assert lanes.asked_hosts(ln) == ["big2"] and lanes.hosts_all_avoided(ln) == []
    w = lanes.host_warning(ln)
    assert "big1" in w and "not asked for" in w and "big2" in w
    s = _script(ln)
    assert '#BSUB -m "big2"' in s and '-m "big1' not in s and "hname!=" not in s
    one = lanes.resolved(p, dict(name="fake", hosts=["big1"]))       # every chosen node left out: asked for, said so
    assert lanes.hosts_all_avoided(one) == ["big1"] and "asked for all the same" in lanes.host_warning(one)
    assert '#BSUB -m "big1"' in _script(one)
    assert lanes.host_warning(lanes.resolved(p, dict(name="fake", hosts=["big2"]))) == ""
    assert "hname!='big1'" in _script(lanes.resolved(p, dict(name="fake")))     # any node: the list applies
    sge = lanes.validate(_lane("sge", hosts=["big1", "big2", "small2"], avoid_hosts=[dict(host="big1")]))
    assert "#$ -l h=big2|small2\n" in _script(sge)
    sl = lanes.validate(_lane(hosts=["big1", "big2"], gpu_survey=SURVEY,
                              avoid_hosts=[dict(host="big1"), dict(host="gone9")]))
    assert "#SBATCH --nodelist=big2\n" in _script(sl)                  # (one left: Slurm's own form for one node)
    sl = lanes.validate(_lane(hosts=["big1", "big2", "small1"], gpu_survey=SURVEY,
                              avoid_hosts=[dict(host="big1"), dict(host="gone9")]))
    assert "#SBATCH --exclude=big1,small2\n" in _script(sl)           # (gone9: not the scheduler's: never named)


def test_slurm_leaves_out_only_the_schedulers_own_nodes():
    """Slurm's --exclude for several nodes is made from the scheduler's own node list (sinfo) only: a Test job's
    hostname that the scheduler does not know made sbatch refuse the whole submission ("Invalid node name")."""
    sv = dict(SURVEY, jobs=[dict(host="testhost9", time=2.0, gpus=[dict(name="a5000", memory_gb=32.0)]),
                            dict(host="big1", time=2.0, gpus=[dict(name="a5000", memory_gb=32.0)])])
    assert "testhost9" in lanes.surveyed_hosts(dict(gpu_survey=sv))    # (still listed on the pages)
    s = _script(_lane(hosts=["big1", "big2"], gpu_survey=sv))
    assert "#SBATCH --exclude=small1,small2\n" in s and "testhost9" not in s
    only_jobs = dict(jobs=sv["jobs"])                                    # a Test job ran, the scheduler was never asked
    with pytest.raises(lanes.LaneError, match="from the scheduler"):
        _script(_lane(hosts=["big1", "testhost9"], gpu_survey=only_jobs))
    with pytest.raises(lanes.LaneError, match="not in the partition's node list"):
        _script(_lane(hosts=["big1", "testhost9"], gpu_survey=sv))     # (a Test job's name is not the scheduler's)
    summ = lanes.survey_summary(dict(gpu_survey=sv))
    assert {n["host"]: n["listed"] for n in summ["node_list"]}["testhost9"] is False


PBS_SELECT = lanes.PBS.replace("#PBS -l ncpus={cpus}\n#PBS -l ngpus={gpus}\n#PBS -l mem={mem_gb}gb\n",
                               "#PBS -l select=1:ncpus={cpus}:ngpus={gpus}:mem={mem_gb}gb\n")


def test_pbs_takes_the_node_in_its_select_line():
    """PBS Pro takes a node by name only per chunk (select=...:host=n): a job-wide -l host= is not valid. A script with
    a select line gets the node added to it; the built-in script (job-wide resources) refuses a node choice, pointing to
    a script of one's own; several nodes stay refused."""
    assert PBS_SELECT != lanes.PBS
    s = _script(_lane("pbs", hosts=["big1"], template=PBS_SELECT))
    assert "#PBS -l select=1:ncpus=1:ngpus=1:mem=2gb:host=big1\n" in s and "-l host=" not in s
    assert "host=" not in _script(_lane("pbs", template=PBS_SELECT))      # any node: the select line as it is
    with pytest.raises(lanes.LaneError, match="select"):
        lanes.validate(_lane("pbs", hosts=["big1"]))                       # the built-in script: no select line
    for t, why in ((PBS_SELECT.replace(":mem={mem_gb}gb", ":mem={mem_gb}gb+1:ncpus=1"), "several kinds"),
                   (PBS_SELECT.replace(":mem={mem_gb}gb", ":mem={mem_gb}gb:host=n9"), "names a node already")):
        with pytest.raises(lanes.LaneError, match=why):
            lanes.validate(_lane("pbs", hosts=["big1"], template=t))
    with pytest.raises(lanes.LaneError, match="one node"):
        lanes.validate(_lane("pbs", hosts=["big1", "big2"], template=PBS_SELECT))
    own = _script(_lane("pbs", hosts=["big1"], template=PBS_SELECT.replace(":mem={mem_gb}gb", ":mem={mem_gb}gb:host={hosts}")))
    assert own.count("host=big1") == 1                                     # ({hosts} placed by the script: not twice)
    # a select line left out for an empty value would take the node with it: refused, not any node
    with pytest.raises(lanes.LaneError, match="chosen node would be left out"):
        lanes.render(lanes.template_of(_lane("pbs", hosts=["big1"], template=PBS_SELECT)),
                     dict(cpus=1, gpus="", mem_gb=2))


def test_extra_flags_that_place_nodes_are_refused_beside_a_node_choice(tmp_path):
    """A lane's (or a job's) extra flags that place nodes themselves (LSF -m, Slurm -w / --nodelist / --exclude / -x,
    PBS host=, SGE -l h=) beside chosen nodes: refused, saying to move the nodes into the node choice. Without chosen
    nodes such flags stay as they were."""
    for kind, extra in (("lsf", '-m "n1 n2"'), ("lsf", "-m n1"), ("slurm", "--nodelist=n1"), ("slurm", "-w n1"),
                        ("slurm", "--exclude=n3"), ("slurm", "-x n3"), ("pbs", "-l select=1:host=n1"), ("sge", "-l h=n1"),
                        ("sge", "-l hostname=n1")):
        t = PBS_SELECT if kind == "pbs" else ""
        assert lanes.validate(_lane(kind, extra=extra, template=t))["extra"] == extra      # alone: as before
        with pytest.raises(lanes.LaneError, match="move those nodes"):
            lanes.validate(_lane(kind, extra=extra, template=t, hosts=["n1"]))
    for kind, extra in (("lsf", "-M 3G"), ("lsf", '-R "rusage[mem=3G]"'), ("slurm", "--mem-per-gpu=10G"),
                        ("slurm", "--qos=high"), ("sge", "-l h_vmem=4G")):
        assert lanes.validate(_lane(kind, extra=extra, hosts=["n1"]))["hosts"] == ["n1"]   # not node flags
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    lanes.save(p, _lane("lsf", name="pinned", extra="-m n7"))
    with pytest.raises(lanes.LaneError, match="move those nodes"):
        lanes.job_lane(p, dict(name="fake", hosts=["n1"], extra="-m n2"))    # a job's own flags
    with pytest.raises(lanes.LaneError, match="move those nodes"):
        lanes.job_lane(p, dict(name="pinned", hosts=["n1"]))                 # the lane's flags, the job's nodes
    assert lanes.job_lane(p, dict(name="pinned")) == dict(name="pinned")


def test_a_save_without_hosts_keeps_the_lanes_default(tmp_path):
    """hosts is in lanes.KEPT: a save that does not send it (an older editor, a script changing one value) keeps the
    lane's default nodes; [] sent clears them."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", hosts=["big1", "big2"]))
    row = {k: v for k, v in lanes.get(p, "fake").items() if k not in ("hosts", "scope")}
    lanes.save(p, dict(row, cpus=4))
    assert lanes.get(p, "fake")["hosts"] == ["big1", "big2"] and lanes.get(p, "fake")["cpus"] == 4
    lanes.save(p, dict(row, hosts=[]))
    assert lanes.get(p, "fake")["hosts"] == []


def test_run_again_says_when_it_cannot_keep_the_lane(tmp_path):
    """Run again copies a job with its lane; when the lane cannot be kept (gone, its nodes refused) the copy runs on this
    machine as before, but says so: lane_dropped in its parameters, a NOTE in its run log, notice in the dashboard's
    answer (it moved to this machine silently)."""
    import numpy as np
    from fastapi.testclient import TestClient

    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    src = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    v = np.zeros((16, 16, 16), np.float32)
    v[6:10, 6:10, 6:10] = 1
    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):
        p.write_mrc(src.out(name), v, 2.0)
    p.set_status(src, "finished", dict(resolution_a=8.0, sym="C1"))
    j = scheduler.queue_job(p, "MaskCreate", dict(map=src.id), {}, lane=dict(name="fake", hosts=["big1"]))
    p.set_status(j, "finished", {})
    ok = scheduler.queue_rerun(p, j)                                   # the lane is there: kept, nothing said
    assert ok.params["lane"] == dict(name="fake", hosts=["big1"]) and not ok.params.get("lane_dropped")
    scheduler.cancel(p, ok)
    lanes.delete(p, "fake")
    again = scheduler.queue_rerun(p, j)
    again = p.job(again.id)
    assert not again.params.get("lane") and "fake" in again.params["lane_dropped"]
    assert "this machine" in again.params["lane_dropped"] and "no compute lane" in again.params["lane_dropped"]
    assert "NOTE:" in open(again.log_path, encoding="utf-8").read() and "fake" in open(again.log_path, encoding="utf-8").read()
    scheduler.cancel(p, again)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    r = c.post("/api/project/rerun", json=dict(job=j.name))
    assert r.status_code == 200 and "this machine" in r.json()["notice"] and "fake" in r.json()["notice"]


def test_the_choice_survives_change_rerun_and_restart(tmp_path):
    import numpy as np
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    src = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    v = np.zeros((16, 16, 16), np.float32)
    v[6:10, 6:10, 6:10] = 1
    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):
        p.write_mrc(src.out(name), v, 2.0)
    p.set_status(src, "finished", dict(resolution_a=8.0, sym="C1"))
    j = scheduler.queue_job(p, "MaskCreate", dict(map=src.id), {}, lane=dict(name="fake", hosts=["big1", "big2"]))
    assert j.params["lane"] == dict(name="fake", hosts=["big1", "big2"])
    j = scheduler.change_lane(p, j, dict(name="fake", hosts="big2", mem_gb=4))
    assert j.params["lane"] == dict(name="fake", hosts=["big2"], mem_gb=4)
    with pytest.raises(ValueError):
        scheduler.change_lane(p, j, dict(name="fake", hosts=["bad name!"]))
    p.set_status(j, "finished", {})                                    # Run again: a copy, the same lane and nodes
    again = scheduler.queue_rerun(p, j)
    assert again.id != j.id and again.params["lane"] == dict(name="fake", hosts=["big2"], mem_gb=4)
    p.set_status(again, "failed", dict(error="x"))                     # Restart in place: the job itself, its lane
    back = scheduler.queue_rerun(p, again)
    assert back.id == again.id and back.status == "queued" and back.params["lane"]["hosts"] == ["big2"]


def test_survey_node_list_and_dashboard(tmp_path):
    s = lanes.survey_summary(dict(gpu_survey=SURVEY))
    assert [n["host"] for n in s["node_list"]] == ["big1", "big2", "small1", "small2"]
    big = s["node_list"][0]
    assert big["n_gpus"] == 4 and big["memory_gb"] == 32.0 and big["label"] == "4x a5000 32 GB" and not big["down"]
    assert s["node_list"][3]["down"]
    from fastapi.testclient import TestClient

    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(gpu_survey=SURVEY))
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    d = c.get("/api/project/lanes").json()
    assert [n["host"] for n in d["lanes"][0]["gpu_summary"]["node_list"]][:2] == ["big1", "big2"]
    assert d["fields"]["hosts"]["label"] == "Nodes"
    r = c.post("/api/project/lanes/preview", json=dict(lane=dict(_lane(), hosts=["big1", "small1"])))
    assert r.status_code == 200 and "#SBATCH --exclude=big2,small2" in r.json()["script"]    # (the saved survey)
    r = c.post("/api/project/lanes/preview", json=dict(lane=dict(_lane(name="new"), hosts=["a", "b"])))
    assert r.status_code == 400 and "Survey GPUs" in r.json()["detail"]
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake", hosts=["big1"])), [], "x")
    p.set_status(j, "queued")
    row = next(x for x in c.get("/api/project").json()["jobs"] if x["id"] == j.id)
    assert row["lane"] == "fake" and row["hosts"] == ["big1"] and not row.get("hosts_default")
    lanes.save(p, _lane(name="big", kind="lsf", hosts=["big1", "big2"]))      # none of its own: the lane's default,
    d = p.new_job("MaskCreate", dict(lane=dict(name="big")), [], "d")         # marked so (the header said
    p.set_status(d, "queued")                                                 # nothing)
    row = next(x for x in c.get("/api/project").json()["jobs"] if x["id"] == d.id)
    assert row["hosts"] == ["big1", "big2"] and row["hosts_default"] is True


# ------------------------------------------------------------------------------------------------- the form (node)
def run(body, data=None):
    src = ("const P = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_node_picker_arithmetic():
    lane = dict(name="fake", kind="slurm", hosts=[], avoid_hosts=[dict(host="big2")],
                gpu_summary=lanes.survey_summary(dict(gpu_survey=SURVEY)))
    got = run("""return {
        parse: P.parse(' a, b  a\\nc '), same: [P.same(['a', 'b'], 'b a'), P.same(['a'], ['a', 'b'])],
        list: P.listing(D.lane.gpu_summary, ['small1', 'extra9']).map(g => [g.label, g.nodes.map(n => n.host + (n.on ? '*' : ''))]),
        value: [P.value(D.lane, []), P.value(D.lane, ['big1']), P.value(Object.assign({}, D.lane, {hosts: ['big1']}), ['big1']),
                P.value(Object.assign({}, D.lane, {hosts: ['big1']}), [])],
        probs: [P.problems(D.lane, ['big1']), P.problems(D.lane, ['big1', 'nope']), P.problems(D.lane, ['a b;']),
                P.problems(Object.assign({}, D.lane, {gpu_summary: {}}), ['big1', 'big2']),
                P.problems(Object.assign({}, D.lane, {kind: 'pbs'}), ['big1', 'big2']),
                P.problems(Object.assign({}, D.lane, {kind: 'lsf'}), ['big1', 'big2']),
                P.problems(Object.assign({}, D.lane, {kind: 'custom', template: '#!/bin/bash\\n{command}'}), ['x']),
                P.problems(Object.assign({}, D.lane, {kind: 'custom', template: '#X {hosts}\\n{command}'}), ['x', 'y'])],
        warn: [P.warnings(D.lane, ['big1', 'big2'], 1), P.warnings(D.lane, ['small1', 'small2'], 4), P.warnings(D.lane, ['big1'], 4),
               P.warnings(D.lane, ['big2'], 1)],
        choice: [P.choice(false, ['a']), P.choice(true, ['a', 'b']), P.choice(true, []), P.choice(true, ' ')],
        jobhost: P.problems(Object.assign({}, D.lane, {gpu_summary: D.withjob}), ['big1', 'testhost9']),
        pbs: [P.problems(Object.assign({}, D.lane, {kind: 'pbs'}), ['big1']),
              P.problems(Object.assign({}, D.lane, {kind: 'pbs', template: '#!/bin/bash\\n#PBS -l select=1:ncpus={cpus}\\n{command}'}), ['big1'])],
        text: [P.text([]), P.text(['a', 'b'])]};""", dict(lane=lane, withjob=lanes.survey_summary(dict(gpu_survey=dict(
        SURVEY, jobs=[dict(host="testhost9", time=2.0, gpus=[])])))))
    assert got["parse"] == ["a", "b", "c"] and got["same"] == [True, False]
    assert got["list"] == [["4x a5000 32 GB", ["big1", "big2"]], ["2x rtx4500 24 GB", ["small1*", "small2"]],
                           ["Not in the survey", ["extra9*"]]]
    assert got["value"] == [None, ["big1"], None, []]                 # (undefined: the lane's own choice)
    p = got["probs"]
    assert p[0] == [] and "not in the partition" in p[1][0] and "not a node name" in p[2][0]
    assert "Survey GPUs" in p[3][0] and "PBS" in p[4][0] and p[5] == [] and "{hosts}" in p[6][0] and p[7] == []
    w = got["warn"]
    assert len(w[0]) == 1 and "big2" in w[0][0] and "left out" in w[0][0] and "only for big1" in w[0][0]
    assert len(w[3]) == 1 and "all the same" in w[3][0]                 # (every chosen node left out)
    c = got["choice"]                                                   # "Only these nodes" with none ticked: refused,
    assert c[0] == {"hosts": []} and c[1] == {"hosts": ["a", "b"]}       # never [] (any node)
    assert "tick at least one node" in c[2]["problem"] and c[3] == c[2]
    assert "not in the partition" in got["jobhost"][0]                  # a Test job's host: not the scheduler's name
    assert "select line" in got["pbs"][0][0] and got["pbs"][1] == []
    assert any("down" in x for x in w[1]) and any("No chosen node has 4 GPUs" in x for x in w[1])
    assert w[2] == [] and got["text"] == ["any node", "a, b"]


def test_mcp_and_api_take_nodes(tmp_path, monkeypatch):
    """MCP new_job: lane {"name", "hosts"} or resources {"hosts"} (through the MCP client: the tool's schema takes a
    dict); compute_lanes lists the surveyed nodes."""
    pytest.importorskip("mcp")
    import asyncio

    import numpy as np
    from mcp import Client

    from celeris import cluster, mcp_server
    monkeypatch.setattr(mcp_server, "_project", None)
    monkeypatch.setattr(cluster, "SETTLE_S", 3600.0)           # (left queued: no scheduler here)
    root = str(tmp_path / "prj")
    p = Project(root)
    lanes.save(p, _lane("lsf", gpu_survey=SURVEY))
    src = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    v = np.zeros((16, 16, 16), np.float32)
    v[6:10, 6:10, 6:10] = 1
    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):
        p.write_mrc(src.out(name), v, 2.0)
    p.set_status(src, "finished", dict(resolution_a=8.0, sym="C1"))

    async def run():
        async with Client(mcp_server.server) as c:
            await c.call_tool("project_open", {"path": root})
            lanes_ = json.loads((await c.call_tool("compute_lanes", {})).content[0].text)
            a = json.loads((await c.call_tool("new_job", {"job_type": "MaskCreate", "inputs": {"map": str(src.id)},
                                                          "lane": {"name": "fake", "hosts": ["big1", "big2"]}})).content[0].text)
            b = json.loads((await c.call_tool("new_job", {"job_type": "MaskCreate", "inputs": {"map": str(src.id)},
                                                          "lane": "fake", "resources": {"hosts": "small1"}})).content[0].text)
            return lanes_, a, b
    lanes_, a, b = asyncio.run(run())
    assert lanes_["fake"]["hosts"] == [] and lanes_["fake"]["nodes"]["big1"] == "4x a5000 32 GB"
    assert "(down)" in lanes_["fake"]["nodes"]["small2"]
    assert a["lane"] == dict(name="fake", hosts=["big1", "big2"]) and b["lane"] == dict(name="fake", hosts=["small1"])
