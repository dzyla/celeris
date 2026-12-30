# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Cluster lanes (lanes.py, cluster.py) against stand-ins of the schedulers' commands (tests/fake_sched: sbatch / squeue
/ sacct / scancel, bsub / bjobs / bkill, qsub / qstat / qdel / qacct, running each script in the background here):
lane files and their checks, the built-in submit scripts, the status parsers, a real (tiny) job submitted, run "on the
node" on its private catalog copy and taken in (Slurm, LSF, PBS, SGE), a job the cluster kills (out of memory, time
limit) failed with the reason, Stop -> cancelled on the cluster, a movie chain as one cluster job, the Python API with
a lane, the lane test. CPU (CELERIS_DEVICE=cpu), ~1-2 min.

    CELERIS_DEVICE=cpu pytest -q tests/test_cluster.py
"""
import json
import os
import sys
import time

import numpy as np
import pytest

from celeris import cluster, gpu, lanes, scheduler
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FAKE = os.path.join(HERE, "fake_sched")
N, APIX = 48, 2.0
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """Lanes in a file of the test's own, the fake schedulers first on PATH, their records in the test's folder."""
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("PATH", FAKE + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_SCHED_DIR", str(tmp_path / "sched"))
    monkeypatch.setenv("FAKE_SCHED_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    monkeypatch.delenv("FAKE_SCHED_KILL", raising=False)
    for k in ("CELERIS_SCRATCH", "CELERIS_SCRATCH_GB"):
        monkeypatch.delenv(k, raising=False)            # (CI sets CELERIS_SCRATCH empty: scratch off)
    monkeypatch.setattr(cluster, "GRACE_S", 2.0)
    monkeypatch.setattr(cluster, "PUBLISH_S", 1.0)
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    cluster._asked.clear()
    cluster._seen.clear()
    for k in list(lanes.Shell._open):                   # (a shell opened by another test has its environment)
        lanes.Shell.drop(k)


def _lane(kind="slurm", name="fake", **kw):
    return dict(dict(name=name, kind=kind, queue="gpu", account="mylab", gpus=0, cpus=1, mem_gb=2, time="00:10:00",
                     python=sys.executable, poll_s=5,
                     setup=f"export PYTHONPATH={REPO}\nexport CELERIS_DEVICE=cpu"), **kw)


def _refinement(p, seed=0):
    """A finished Refine3D job with half maps and a map (a MaskCreate job's input)."""
    rng = np.random.default_rng(seed)
    r = (np.arange(N) + 0.5) * APIX
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    c = N * APIX / 2
    v = (np.exp(-((x - c + 10) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 50.0)
         + np.exp(-((x - c - 10) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 50.0)).astype(np.float32)
    j = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    h1, h2 = (v + 0.05 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    for name, m in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
        p.write_mrc(j.out(name), m, APIX)
    p.set_status(j, "finished", dict(resolution_a=8.0, sym="C1"))
    return j


def _follow(p, ids, timeout=120.0, until=("finished", "failed", "cancelled")):
    """poll() as the dashboard's queue does, until every job has ended."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        cluster.submit_ready(p, log=lambda *a: None)
        cluster.poll(p, force=True, log=lambda *a: None)
        if all(p.job(i).status in until for i in ids):
            return [p.job(i) for i in ids]
        time.sleep(0.4)
    raise AssertionError(f"still {[p.job(i).status for i in ids]} after {timeout} s: "
                         + " | ".join(open(cluster.cluster_log(p.job(i)), encoding="utf-8").read()[-800:] for i in ids
                                      if os.path.exists(cluster.cluster_log(p.job(i)))))


# ------------------------------------------------------------------------------------------------- lanes and scripts
def test_lane_files_scopes_and_checks(tmp_path):
    p = Project(str(tmp_path / "prj"))
    assert lanes.load(p) == {} and lanes.local_env() == {}
    lanes.save(p, _lane(name="gpu-cluster", queue="gpu"))
    lanes.save(p, _lane(name="gpu-cluster", queue="ours", account="lab2"), scope="project")   # the user's wins
    lanes.save(p, _lane(name="ours", queue="ours"), scope="project")
    lanes.save(p, _lane(name="cpu", kind="lsf", queue="short", gpus=0))
    ls = lanes.load(p)
    assert set(ls) == {"gpu-cluster", "cpu", "ours"} and ls["gpu-cluster"]["queue"] == "gpu" \
        and ls["gpu-cluster"]["scope"] == "user" and ls["cpu"]["kind"] == "lsf" and ls["ours"]["scope"] == "project"
    lanes.delete(p, "ours", "project")
    assert lanes.load(None)["gpu-cluster"]["queue"] == "gpu"          # without the project: the user's own
    assert "gpu-cluster" in open(tmp_path / "lanes.yaml", encoding="utf-8").read()
    assert json.load(open(os.path.join(p.root, "project.json"), encoding="utf-8"))["lanes"][0]["account"] == "lab2"
    bad = [dict(name="local"), dict(name="has space"), dict(name="x", kind="moab"), dict(name="x", time="soon"),
           dict(name="x", template="#!/bin/bash\necho no command"), dict(name="x", template="#!/bin/bash\n{commnd}\n"),
           dict(name="x", kind="custom"), dict(name="x", job_id="no group"), dict(name="x", path_map=[["rel", "/a"]])]
    for b in bad:
        with pytest.raises(lanes.LaneError):
            lanes.validate(b)
    ok = lanes.validate(dict(name="x", template="#!/bin/bash\ncd ${TMPDIR}\n{command}\n"))   # shell variables: fine
    assert ok["kind"] == "slurm"
    lanes.delete(p, "cpu")
    assert set(lanes.load(p)) == {"gpu-cluster"}
    lanes.save_local(dict(scratch="/tmp/scr", scratch_gb=50))
    assert lanes.local_env() == dict(CELERIS_SCRATCH="/tmp/scr", CELERIS_SCRATCH_GB="50")
    assert lanes.job_lane(p, "local") is None and lanes.job_lane(p, "") is None
    assert lanes.job_lane(p, dict(name="gpu-cluster", gpus=2, queue="")) == dict(name="gpu-cluster", gpus=2)
    with pytest.raises(lanes.LaneError):
        lanes.job_lane(p, "nowhere")
    assert lanes.default_lane(p) == ""                                  # the form's "Run on": this machine
    lanes.save_local_value("default_lane", "nowhere")
    assert lanes.default_lane(p) == ""                                  # a lane that does not exist: ignored
    lanes.save_local_value("default_lane", "gpu-cluster")
    assert lanes.default_lane(p) == "gpu-cluster"


def test_slurm_script_is_not_requeued_and_appends_its_log():
    """A Slurm requeue (NODE_FAIL, preemption) started the same submission again - same attempt, same catalog copy:
    no attempt check tells the two runs apart, and the requeued one truncated the output file the first still wrote
    (runs of NUL bytes). The built-in script asks for no requeue (Celeris resubmits stuck jobs with a new attempt)
    and appends to its output file."""
    s = lanes.render(lanes.SLURM, lanes.values(lanes.validate(_lane()), "python -m celeris.cluster run /p 7 --chain 7",
                                               "celeris_p_007", "/p/jobs/007_x/j007_cluster.log", "/p/jobs/007_x"))
    assert "#SBATCH --no-requeue\n" in s and "#SBATCH --open-mode=append\n" in s


def test_ingest_writes_the_particle_count_of_the_catalog(tmp_path):
    """The node writes an Extract's summary.json from its own catalog copy (a part: its share; an earlier submission:
    its own): the page said 739 particles while the catalog held 1,814. After an ingest the summary's particles and
    micrographs are the catalog's."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Extract", dict(picks=0), [], "ex")
    with p._db() as c:
        c.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                      [(j.id, m, "particles", f"s{m}.mrcs", n, 64, 2.0, 0.0) for m, n in ((1, 1000), (2, 814), (3, 0))])
    p.write_summary(j, dict(particles=739, micrographs=1, box=64))
    cluster._count_particles(p, p.job(j.id))
    s = p.summary_of(p.job(j.id))
    assert s["particles"] == 1814 and s["micrographs"] == 3 and s["box"] == 64


def test_builtin_scripts():
    vals = lambda lane: lanes.values(lanes.validate(lane), "python -m celeris.cluster run /p 7 --chain 7",
                                     "celeris_p_007", "/p/jobs/007_x/j007_cluster.log", "/p/jobs/007_x")
    s = lanes.render(lanes.SLURM, vals(_lane(account="", gpus=2, extra="--qos=high\n--constraint=a100",
                                             scratch="$TMPDIR/celeris", scratch_gb=100, setup="module load cuda")))
    assert "#SBATCH --partition=gpu" in s and "#SBATCH --gres=gpu:2" in s and "--account" not in s
    assert "#SBATCH --qos=high\n#SBATCH --constraint=a100" in s and "#SBATCH --time=00:10:00" in s
    assert 'export CELERIS_SCRATCH="$TMPDIR/celeris"' in s and 'CELERIS_SCRATCH_GB="100"' in s
    assert "##SBATCH --tmp=100G" in s and "module load cuda\n" in s and s.rstrip().endswith("--chain 7")
    s0 = lanes.render(lanes.SLURM, vals(_lane(gpus=0)))          # no GPUs, no scratch: those lines left out
    assert "--gres" not in s0 and "--tmp" not in s0 and "#SBATCH {extra}" not in s0 and "#SBATCH --account=mylab" in s0
    mig = lanes.render(lanes.SLURM, vals(_lane(gpus=0, extra="--gres=gpu:rtx_pro_6000_1g.24gb:1\n--qos=gpu-normal")))
    assert "#SBATCH --gres=gpu:rtx_pro_6000_1g.24gb:1\n#SBATCH --qos=gpu-normal" in mig     # a MIG slice (docs/clusters.md)
    assert mig.count("--gres") == 1
    lsf = lanes.render(lanes.LSF, vals(_lane(kind="lsf", gpus=1, time="1-02:30:00")))
    assert '#BSUB -gpu "num=1"' in lsf and "#BSUB -W 26:30" in lsf and "#BSUB -q gpu" in lsf
    assert lsf.count("j007_cluster.log") >= 2 and "#BSUB -e " in lsf    # stdout and stderr named: never the node's default
    pbs = lanes.render(lanes.PBS, vals(_lane(kind="pbs", gpus=1)))
    assert "#PBS -l ngpus=1" in pbs and "#PBS -l walltime=00:10:00" in pbs and "cd /p/jobs/007_x" in pbs
    sge = lanes.render(lanes.SGE, vals(_lane(kind="sge", cpus=4)))
    assert "#$ -pe smp 4" in sge and "#$ -q gpu" in sge and "#$ -l gpu=" not in sge
    for k in lanes.KINDS:                                           # every kind's script: a placeholder of its own
        assert "{command}" in lanes.KINDS[k]["template"]
    assert lanes.to_node(dict(path_map=[["/data/prj", "/cluster/prj"]]), "/data/prj/jobs/1") == "/cluster/prj/jobs/1"
    assert lanes.to_node(dict(path_map=[["/data/prj", "/cluster/prj"]]), "/data/prj2/x") == "/data/prj2/x"


def test_memory_per_core(tmp_path):
    """mem_per_cpu_gb: --mem-per-cpu instead of --mem on Slurm, the cores' total for a script without that line, per slot
    on SGE; a job's own total goes over the lane's value per core."""
    def script(lane):
        lane = lanes.validate(lane)
        return lanes.render(lanes.template_of(lane), lanes.values(lane, "run", "j", "/p/l.log", "/p"))
    s = script(_lane(cpus=8, mem_gb=64, mem_per_cpu_gb=3.75))
    assert "#SBATCH --mem-per-cpu=3840M\n" in s and "--mem=" not in s
    s = script(_lane(cpus=8, mem_gb=64))
    assert "#SBATCH --mem=64G\n" in s and "--mem-per-cpu" not in s
    own = lanes.SLURM.replace("#SBATCH --mem-per-cpu={mem_per_cpu_mb}M\n", "")      # a lane's script from before the setting
    assert "#SBATCH --mem=30G\n" in script(_lane(cpus=8, mem_per_cpu_gb=3.75, template=own))
    assert "#SBATCH --mem=12G\n" in script(_lane(cpus=3, mem_per_cpu_gb=3.75, template=own))      # whole GB, rounded up
    assert "#BSUB -M 32G\n" in script(_lane(kind="lsf", cpus=8, mem_per_cpu_gb=4))
    assert "#PBS -l mem=32gb\n" in script(_lane(kind="pbs", cpus=8, mem_per_cpu_gb=4))
    assert "#$ -l h_vmem=4G\n" in script(_lane(kind="sge", cpus=8, mem_per_cpu_gb=4))
    with pytest.raises(lanes.LaneError, match="mem_per_cpu_gb: not negative"):
        lanes.validate(_lane(mem_per_cpu_gb=-1))
    p = Project(str(tmp_path / "p"))
    lanes.save(p, _lane(name="percore", cpus=8, mem_gb=64, mem_per_cpu_gb=4), scope="project")
    if lanes.pending(lanes.get(p, "percore"), p.root):
        lanes.approve(p, "percore")
    for own_, want in (({}, "--mem-per-cpu=4096M"), (dict(mem_gb=100), "--mem=100G"), (dict(cpus=2), "--mem-per-cpu=4096M"),
                       (dict(mem_per_cpu_gb=6), "--mem-per-cpu=6144M")):
        s = script(lanes.resolved(p, lanes.job_lane(p, dict(name="percore", **own_))))
        assert want in s and s.count("#SBATCH --mem") == 1, own_


def test_status_parsers():
    sq = "101|PENDING|(Priority)\n102|RUNNING|gpu-node07\n"
    sa = "103|TIMEOUT|0:0|gpu-node02\n104|OUT_OF_MEMORY|0:125|gpu-node03\n105|COMPLETED|0:0|n1\n106|CANCELLED by 1000|0:15|n1\n107|FAILED|2:0|n1"
    s = lanes.parse_slurm(sq + sa)
    assert s["101"] == dict(state="pending", where="behind jobs with a higher priority", raw="PENDING") and s["102"]["where"] == "gpu-node07"
    assert s["103"]["reason"].endswith("time limit") and "out of memory" in s["104"]["reason"]
    assert s["105"]["state"] == "done" and "cancelled" in s["106"]["reason"] and "exit code 2" in s["107"]["reason"]
    b = lanes.parse_lsf("201|PEND|-\n202|RUN|node3\n203|EXIT|node4\n")
    assert b["201"]["state"] == "pending" and b["202"]["where"] == "node3" and b["203"]["state"] == "failed"
    bl = lanes.parse_lsf("Job <203>, Job Name <x>, User <u>, Status <EXIT>, Queue <normal>\n"
                         "Started 1 Task(s) on Host(s) <node4>\nTERM_MEMLIMIT: job killed after reaching LSF memory "
                         "usage limit.\n\nJob <204>, Job Name <y>, User <u>, Status <EXIT>\n Exited with exit code 3.\n")
    assert "out of memory" in bl["203"]["reason"] and bl["203"]["where"] == "node4" and "exit code 3" in bl["204"]["reason"]
    q = lanes.parse_pbs("Job Id: 301.srv\n    job_state = R\n    exec_host = n9/0*8\n\nJob Id: 302.srv\n"
                        "    job_state = F\n    Exit_status = -29\n\nJob Id: 303.srv\n    job_state = C\n    exit_status = 0\n")
    assert q["301.srv"]["where"] == "n9" and q["302"]["reason"].endswith("time limit") and q["303"]["state"] == "done"
    g = lanes.parse_sge("job-ID prior name user state submit/start at queue slots\n----\n"
                        "  401 0.5 a u qw 10/31/2026 10:00:00 1\n  402 0.5 b u r 10/31/2026 10:00:00 gpu.q@n5 1\n"
                        "  403 0.5 c u Eqw 10/31/2026 10:00:00 1\n")
    assert g["401"]["state"] == "pending" and g["402"]["where"] == "n5" and g["403"]["state"] == "failed"
    a = lanes.parse_sge("=====\nqname all.q\nhostname n5\njobnumber 404\nfailed 37  : qmaster enforced h_rt, h_cpu, "
                        "or h_vmem limit\nexit_status 137\n")
    assert a["404"]["state"] == "failed" and "limit" in a["404"]["reason"]
    sm = lanes.parse_simple("9 running node1\n10 PEND\n11 failed disk full\n")
    assert sm["9"]["where"] == "node1" and sm["10"]["state"] == "pending" and sm["11"]["reason"] == "disk full"
    lane = dict(kind="slurm", queue="gpu")
    assert lanes.describe_state(lane, s["101"]) == "pending in partition gpu (behind jobs with a higher priority)"
    assert lanes.describe_state(lane, s["102"]) == "running on gpu-node07"


def test_parts_stage_into_one_table_without_merging(tmp_path, monkeypatch):
    """Parts of a split movie chain append to the same picks / particles table from several nodes: one part's
    shard merge took the others' staged files (FileNotFoundError .../picks/staging/00000153.npz on 7 of 8 parts of
    the EMPIAR-10204 run). With DEFER_FLUSH appends only stage; the finishing part's close() merges them all."""
    from celeris import tables
    monkeypatch.setattr(tables, "DEFER_FLUSH", True)
    a, b = tables.ShardedTable(str(tmp_path / "t"), shard_size=3), tables.ShardedTable(str(tmp_path / "t"), shard_size=3)
    for m in range(10):
        (a if m % 2 else b).append(m, dict(x=np.full(m + 1, m, np.float32)))
    assert len(os.listdir(tmp_path / "t" / "staging")) == 10 and not a.index["shards"]
    monkeypatch.setattr(tables, "DEFER_FLUSH", False)
    t = tables.ShardedTable(str(tmp_path / "t"), shard_size=3)
    t.close()
    assert sorted(t.movies()) == list(range(10)) and not os.listdir(tmp_path / "t" / "staging")
    assert len(t.read()["x"]) == sum(range(1, 11))


@needs_device
def test_parts_leave_out_micrographs_curate_rejects(tmp_path, monkeypatch):
    """A Pick job never picks the micrographs its Curate job rejects: they are not movies to do (they made every run
    of the EMPIAR-10204 chain again 8 cluster jobs for 104 such micrographs)."""
    from celeris import curate
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=5)
    cu = p.new_job("Curate", dict(micrographs=mc.id), [mc], "c")
    p.set_status(cu, "finished", dict(limits={}))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, curate=cu.id, region_filter=False), lane="fake")
    bad = set(p.movies()["id"].tolist()[:2])
    monkeypatch.setattr(curate, "accepted", lambda project, job, i: int(i) not in bad)
    shares = cluster._split(p, [p.job(pk.id)], 3)
    assert sorted(sum(shares, [])) == sorted(set(p.movies()["id"]) - bad)


def test_unreadable_movies_merged_as_counts(tmp_path):
    """The parts' MotionCtf `unreadable` ({stem: runs}) merged by the finishing part stayed a dict (a list of stems
    failed the finish: 'list' object has no attribute 'items'); a list from that version is still read."""
    from celeris import pipeline as pl
    assert cluster._unreadable({"a": 2}) == {"a": 2} and cluster._unreadable(["a", "b"]) == {"a": 1, "b": 1}
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("MotionCtf", dict(unreadable=["bad"]), [], "x")
    pl._note_unreadable(p, j, ["bad"])
    assert p.job(j.id).params["unreadable"] == {"bad": 2}


def test_lane_commands_in_an_open_shell():
    """lane "shell": the commands run in one shell kept open (one ssh login for all of them): exit code, stdout and
    stderr apart, a command that does not answer in time or a shell that ended -> a new shell for the next one."""
    sh = "bash --norc --noprofile -s"
    assert lanes.run_cmd("echo out; echo err >&2; exit 3", shell=sh) == (3, "out\n", "err\n")
    first = lanes.Shell.get(sh)
    assert lanes.run_cmd("echo -n x; cat", shell=sh) == (0, "x", "")          # (stdin is not the shell's)
    assert lanes.Shell.get(sh) is first                                         # the same shell
    assert lanes.run_cmd("sleep 5", timeout=0.5, shell=sh)[0] == 124
    assert lanes.run_cmd("echo again", shell=sh) == (0, "again\n", "") and lanes.Shell.get(sh) is not first
    dead = lanes.Shell.get(sh)                  # (one shell: a second get() after the kill can open a new one, and
    dead.p.kill()                               # waiting for that one never ended)
    dead.p.wait()
    assert lanes.run_cmd("echo after", shell=sh) == (0, "after\n", "")       # a dead shell is opened anew
    lane = lanes.validate(_lane("lsf", shell=sh))
    assert lane["shell"] == sh and lanes.validate(_lane())["shell"] == ""


def test_catalog_copy_maps_movie_paths(tmp_path):
    p = Project(str(tmp_path / "prj"))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "m1.tif").write_bytes(b"x" * 100)
    p.import_movies([str(tmp_path / "raw" / "m1.tif")])
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, dict(path_map=[[str(tmp_path / "raw"), "/node/raw"]]))
    import sqlite3
    c = sqlite3.connect(dst)
    assert [r[0] for r in c.execute("SELECT path FROM movies")] == ["/node/raw/m1.tif"]
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"      # one file: no -wal / -shm needed
    c.close()
    assert p.movies()["path"].tolist() == [str(tmp_path / "raw" / "m1.tif")]   # the project's own: unchanged


def test_catalog_copy_maps_setting_paths(tmp_path):
    """A gain reference (or mask, MTF file) typed on this machine is the nodes' path in the node's copy, and this
    machine's again when the node's parameters are taken in."""
    import sqlite3
    p = Project(str(tmp_path / "prj"))
    here, there = str(tmp_path / "raw"), "/node/raw"
    lanes.save(p, _lane(path_map=[[here, there]]), scope="project")
    j = p.new_job("MotionCtf", dict(gain=here + "/gain.mrc", other="/elsewhere/x.mrc", n=3,
                                    lane=dict(name="fake")), [], "g")
    p.update_params(j, cluster_lane="fake", run_device="cluster")
    p.set_status(j, "running")
    dst = str(tmp_path / "copy" / "catalog.db")
    cluster._copy_catalog(p.db_path, dst, lanes.get(p, "fake"))
    c = sqlite3.connect(dst)
    node = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    assert node["gain"] == "/node/raw/gain.mrc" and node["other"] == "/elsewhere/x.mrc" and node["n"] == 3
    node["gain_orientation"] = "rotate 270"
    c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(node), j.id))
    c.commit()
    c.close()
    assert p.job(j.id).params["gain"] == here + "/gain.mrc"              # the project's own: unchanged
    cluster.ingest(p, [j.id], dst)
    got = p.job(j.id).params
    assert got["gain"] == here + "/gain.mrc" and got["gain_orientation"] == "rotate 270"
    assert cluster.map_paths({"a": [here, here + "x"]}, [(here, there)]) == {"a": [there, here + "x"]}


# ------------------------------------------------------------------------------------------------- jobs on lanes
@needs_device
@pytest.mark.parametrize("kind,flavor", [("slurm", ""), ("lsf", ""), ("pbs", "pbs"), ("sge", "sge"), ("lsf", "shell")])
def test_job_on_a_cluster_lane(tmp_path, monkeypatch, kind, flavor):
    if flavor not in ("", "shell"):
        monkeypatch.setenv("FAKE_SCHED_FLAVOR", flavor)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(kind, **({"shell": "bash --norc --noprofile -s"} if flavor == "shell" else {})))
    r = _refinement(p)
    with pytest.raises(ValueError):                                 # a job that waits for the user: this machine
        scheduler.queue_job(p, "Select", dict(source=r.id), {}, lane="fake")
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", mem_gb=3))
    assert j.params["lane"] == dict(name="fake", mem_gb=3)
    assert scheduler.next_job(p, where="local") is None and scheduler.next_job(p, where="cluster").id == j.id
    sub = cluster.submit_ready(p, log=lambda *a: None)
    j = p.job(j.id)
    assert [x.id for x in sub] == [j.id] and j.status == "running" and j.params["run_device"] == "cluster"
    assert j.params["cluster_id"] and p.is_running(j)
    assert scheduler.gpus_in_use(p, 2) == {0: 0, 1: 0}               # no GPU of this machine taken
    assert p.reap_stale() == []                                      # not "crashed": its process is not here
    script = open(j.file(f"j{j.id:03d}_submit.sh"), encoding="utf-8").read()
    assert "-m celeris.cluster run" in script and ("3G" in script or "3gb" in script)
    (j,) = _follow(p, [j.id])
    assert j.status == "finished", p.summary_of(j)
    assert j.find("mask.mrc") and j.params["cluster_state"] == "ended" and j.params["lane"] == dict(name="fake", mem_gb=3)
    assert j.params["run_host"] and j.params["run_pid"] != os.getpid()
    d = cluster.cluster_dir(j)
    assert os.path.exists(os.path.join(d, "exit.json")) and json.load(open(os.path.join(d, "exit.json"), encoding="utf-8"))["ok"]
    log = open(cluster.cluster_log(j), encoding="utf-8").read()
    assert "catalog copy in" in log                                  # it ran on its own copy, not on project.db
    assert f"{j.name} | finished" in open(os.path.join(p.root, "JOBS.md"), encoding="utf-8").read()
    again = scheduler.queue_rerun(p, j)                              # run again: the same lane and resources
    assert again.params["lane"] == dict(name="fake", mem_gb=3)


@needs_device
@pytest.mark.parametrize("kind,flavor", [("lsf", ""), ("slurm", ""), ("pbs", "pbs"), ("sge", "sge")])
def test_a_job_kept_to_chosen_nodes(tmp_path, monkeypatch, kind, flavor):
    """A job's own nodes (lane resource hosts) reach its script as the scheduler's flag and the scheduler runs it there;
    a chosen node on the lane's list of nodes left out is asked for all the same, with a warning in the submission's
    log, its script and its parameters; Run again keeps the nodes."""
    if flavor:
        monkeypatch.setenv("FAKE_SCHED_FLAVOR", flavor)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(kind, **({"template": PBS_SELECT} if kind == "pbs" else {})))
    lanes.avoid_host(p, "fake", "fakenode2", why="stuck before")
    r = _refinement(p)
    with pytest.raises(ValueError, match="nodes"):
        scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", hosts=["no;de"]))
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", hosts=["fakenode2"]))
    lines = []
    cluster.submit_ready(p, log=lines.append)
    j = p.job(j.id)
    script = open(j.file(f"j{j.id:03d}_submit.sh"), encoding="utf-8").read()
    flag = dict(lsf='#BSUB -m "fakenode2"', slurm="#SBATCH --nodelist=fakenode2", pbs=":host=fakenode2\n",
                sge="#$ -l h=fakenode2")[kind]
    assert flag in script and "hname!=" not in script and "--exclude" not in script and "h=!(" not in script
    assert "# celeris: warning: node fakenode2 is on the list of nodes left out" in script
    assert any("warning" in x and "fakenode2" in x for x in lines), lines
    assert j.params["cluster_hosts"] == ["fakenode2"] and "fakenode2" in j.params["cluster_hosts_note"]
    rec = json.load(open(os.path.join(str(tmp_path / "sched"), f"{j.params['cluster_id'].split('.')[0]}.json"),
                         encoding="utf-8"))
    assert rec["node_ok"] == "fakenode2"                               # the scheduler put it there
    (j,) = _follow(p, [j.id])
    assert j.status == "finished", p.summary_of(j)
    assert j.params["lane"] == dict(name="fake", hosts=["fakenode2"])
    again = scheduler.queue_rerun(p, j)
    assert again.params["lane"] == dict(name="fake", hosts=["fakenode2"])


PBS_SELECT = lanes.PBS.replace("#PBS -l ncpus={cpus}\n#PBS -l ngpus={gpus}\n#PBS -l mem={mem_gb}gb\n",
                               "#PBS -l select=1:ncpus={cpus}:mem={mem_gb}gb\n")    # (PBS Pro: a node only per chunk)
FAKE_NODES = dict(scheduler=dict(time=1.0, nodes=[dict(host=h, state="idle", gpus=[], partitions=["gpu"])
                                                  for h in ("fakenode1", "fakenode2", "fakenode3")]),
                  jobs=[dict(host="testhost9", time=2.0, gpus=[])])   # (a Test job's hostname the scheduler does not know)


@needs_device
@pytest.mark.parametrize("kind,flavor", [("lsf", ""), ("slurm", ""), ("sge", "sge")])
def test_a_job_kept_to_several_nodes(tmp_path, monkeypatch, kind, flavor):
    """Several chosen nodes reach the scheduler as "any one of them" and it runs the job on one of them (LSF -m "a b",
    SGE -l h=a|b, Slurm --exclude= the scheduler's other nodes - never a Test job's hostname, which sbatch refuses);
    a chosen node on the lane's list of nodes left out is not asked for while another chosen node remains."""
    if flavor:
        monkeypatch.setenv("FAKE_SCHED_FLAVOR", flavor)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(kind, gpu_survey=FAKE_NODES))
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", hosts=["fakenode2", "fakenode3"]))
    cluster.submit_ready(p, log=lambda *a: None)
    j = p.job(j.id)
    assert j.params.get("cluster_id"), p.summary_of(j)
    rec = json.load(open(os.path.join(str(tmp_path / "sched"), f"{j.params['cluster_id'].split('.')[0]}.json"),
                         encoding="utf-8"))
    assert sorted(rec["allowed"]) == ["fakenode2", "fakenode3"] and rec["node_ok"] == "fakenode2"
    (j,) = _follow(p, [j.id])
    assert j.status == "finished", p.summary_of(j)

    lanes.avoid_host(p, "fake", "fakenode2", why="stuck before")         # one chosen node left out: the other only
    k = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", hosts=["fakenode2", "fakenode3"]))
    lines = []
    cluster.submit_ready(p, log=lines.append)
    k = p.job(k.id)
    rec = json.load(open(os.path.join(str(tmp_path / "sched"), f"{k.params['cluster_id'].split('.')[0]}.json"),
                         encoding="utf-8"))
    assert rec["allowed"] == ["fakenode3"] and k.params["cluster_hosts"] == ["fakenode3"]
    assert "not asked for" in k.params["cluster_hosts_note"] and any("not asked for" in x for x in lines), lines
    (k,) = _follow(p, [k.id])
    assert k.status == "finished", p.summary_of(k)


@needs_device
@pytest.mark.parametrize("kind,why", [("slurm", "out of memory"), ("lsf", "out of memory"), ("pbs", "time limit")])
def test_killed_by_the_cluster_fails_with_its_reason(tmp_path, monkeypatch, kind, why):
    monkeypatch.setenv("FAKE_SCHED_KILL", {"out of memory": "OUT_OF_MEMORY:0.5", "time limit": "TIMEOUT:0.5"}[why])
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(kind))
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    after = p.new_job("Refine3D", dict(lane=dict(name="fake")), [j], "after")   # queued on it
    p.set_status(after, "queued")
    (j,) = _follow(p, [j.id])
    assert j.status == "failed" and why in p.summary_of(j)["error"], p.summary_of(j)
    assert str(j.params["cluster_id"]) in p.summary_of(j)["error"]
    assert scheduler.next_job(p) is None and p.job(after.id).status == "failed"    # queued on it: fails too


def test_a_running_job_says_what_it_does(tmp_path, monkeypatch):
    """Running with its node runner's heartbeat: the state shows its last log line and its GPUs' use."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "x")
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_id="99", cluster_head=j.id,
                    cluster_chain=[j.id])
    p.set_status(j, "running")
    os.makedirs(cluster.cluster_dir(j), exist_ok=True)
    open(os.path.join(cluster.cluster_dir(j), "started.json"), "w", encoding="utf-8").write("{}")
    json.dump(dict(samples=[dict(gpus=[dict(util=90.0), dict(util=70.0)])]),
              open(os.path.join(cluster.cluster_dir(j), "resources.json"), "w", encoding="utf-8"))
    open(os.path.join(j.path, f"j{j.id:03d}_run.log"), "w", encoding="utf-8").write(
        "2026-11-01 17:31:11 -0700 [3d] particles it 1/10: align 8.0 A\n")
    monkeypatch.setattr(lanes, "status", lambda lane, ids: {"99": dict(state="running", where="8*node7")})
    cluster.poll(p, force=True, log=lambda *a: None)
    assert p.job(j.id).params["cluster_where"] == "running on 8*node7 · [3d] particles it 1/10: align 8.0 A · GPUs 80 %"


@needs_device
def test_a_job_stuck_on_a_node_goes_elsewhere(tmp_path, monkeypatch):
    """LSF said RUN on a node that never started the job (no output, MEM 0, 40 min): after STUCK_S the node is left
    out of the lane's submissions (avoid_hosts, kept with the lane; LSF select[hname!=...]) and the job is cancelled
    and submitted again - it then runs elsewhere. A pending job shows the scheduler's reason in plain words."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", stuck_s=45))             # longer than a fake node's cold imports on a loaded shared disk
    r = _refinement(p)
    monkeypatch.setenv("FAKE_SCHED_PENDING", "30")
    monkeypatch.setenv("FAKE_SCHED_PEND_REASON", "Job's requirements for reserving resource (ngpus_physical) not "
                                                 "satisfied: 3 hosts;")
    w = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    cluster.poll(p, force=True, log=lambda *a: None)
    assert p.job(w.id).params["cluster_where"].startswith("pending in queue gpu (waiting for free GPUs: Job's")
    scheduler.stop(p, w)

    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.2")
    monkeypatch.setenv("FAKE_SCHED_STUCK", "1")                     # fakenode1 takes jobs and never starts them
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    lines = []
    t0 = time.time()
    while time.time() - t0 < 300 and p.job(j.id).status != "finished":
        cluster.submit_ready(p, log=lines.append)
        cluster.poll(p, force=True, log=lines.append)
        time.sleep(0.3)
    j = p.job(j.id)
    assert j.status == "finished", (p.summary_of(j), lines)
    assert [h["host"] for h in lanes.get(p, "fake")["avoid_hosts"]] == ["fakenode1"]
    assert j.params["stuck_resubmits"] == 1 and "not started and no output for" in j.params["stuck_last"]
    assert "hname!='fakenode1'" in open(j.file(f"j{j.id:03d}_submit.sh"), encoding="utf-8").read()
    assert any("left out" in x for x in lines) and any("submitted again" in x for x in lines)
    lanes.save(p, dict(lanes.get(p, "fake"), cpus=2))                  # the lane editor keeps the list
    assert lanes.get(p, "fake")["avoid_hosts"][0]["host"] == "fakenode1"
    lanes.clear_avoided(p, "fake", "fakenode1")
    assert lanes.get(p, "fake")["avoid_hosts"] == []
    assert lanes.avoid_flags(dict(kind="slurm", avoid_hosts=[dict(host="n1"), dict(host="n2")])) == "--exclude=n1,n2"



def test_a_job_whose_log_grows_is_not_stuck(tmp_path, monkeypatch):
    """A shared cluster (Slurm, GPFS): a ROCm torch environment's first import on a node that had not read it printed nothing
    for > 5 min; the job was taken for stuck twice and two healthy nodes were left out. Each change of the job's log
    restarts the stuck time (stuck_s, a lane setting), the message says how long it was silent, and a resubmission
    keeps the old log as .1. A node that never runs the script (no log at all: the LSF case) is still caught."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("slurm", stuck_s=300))
    lane = lanes.get(p, "fake")
    assert cluster.stuck_s(lane) == 300 and cluster.stuck_s(dict(stuck_s=0)) == cluster.STUCK_S

    def job(cid):
        j = p.new_job("MaskCreate", dict(map=0), [], "stuck" + cid)
        p.set_status(j, "running")
        p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_head=j.id, cluster_chain=[j.id],
                        cluster_id=cid, lane=dict(name="fake"))
        return p.job(j.id)

    cancelled = []
    monkeypatch.setattr(lanes, "cancel", lambda ln, cid: cancelled.append(cid) or "")
    st = dict(state="running", where="8*node3")
    stuck = lambda j, now: cluster._stuck(p, lane, [p.job(j.id)], p.job(j.id), st, [cluster.cluster_dir(j)], now,
                                          lambda *a: None)
    j = job("7")
    log = cluster.cluster_log(j)
    t0 = 1000.0
    assert stuck(j, t0) == ""                                    # first seen running: the clock starts
    open(log, "w", encoding="utf-8").write("[celeris] job script started on node3\n")
    assert stuck(j, t0 + 200) == ""                              # the script's first line
    assert stuck(j, t0 + 450) == ""                              # 450 s running, 250 s silent
    with open(log, "a", encoding="utf-8") as f:
        f.write("[probe] torch imported\n")
    assert stuck(j, t0 + 600) == ""
    assert stuck(j, t0 + 899) == "" and not cancelled            # 299 s after the last new line
    assert stuck(j, t0 + 901) == "resubmitted" and cancelled == ["7"]
    j = p.job(j.id)
    assert j.status == "queued" and "not started and no output for 301 s" in j.params["stuck_last"]
    assert [h["host"] for h in lanes.get(p, "fake")["avoid_hosts"]] == ["node3"]

    monkeypatch.setattr(lanes, "submit", lambda ln, script: "8")    # the next attempt's log starts empty
    cluster._submit_script(p, lanes.resolved(p, dict(name="fake")), j, [j])
    assert not os.path.exists(log) and "probe" in open(log + ".1", encoding="utf-8").read()

    s = job("9")                                                 # never ran the script: no log, caught as before
    assert stuck(s, t0) == "" and stuck(s, t0 + 299) == ""
    assert stuck(s, t0 + 301) == "resubmitted" and cancelled == ["7", "9"]

def test_a_stuck_job_kept_to_chosen_nodes(tmp_path, monkeypatch):
    """A job kept to chosen nodes that sat on one of them without starting: the node goes on the lane's list and the
    job goes again to its other chosen nodes, the log saying which (it was sent back to the same node while
    the log said "without" it). A job kept to one node (or to nodes all on the list now) is cancelled and failed,
    naming the node and saying to choose others - never sent back to the node it sat on."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", stuck_s=300))
    lane = lanes.get(p, "fake")

    def job(cid, hosts):
        j = p.new_job("MaskCreate", dict(map=0), [], "stuck" + cid)
        p.set_status(j, "running")
        p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_head=j.id, cluster_chain=[j.id],
                        cluster_id=cid, lane=dict(name="fake", hosts=hosts), cluster_state="running")
        return p.job(j.id)

    cancelled, lines = [], []
    monkeypatch.setattr(lanes, "cancel", lambda ln, cid: cancelled.append(cid) or "")
    stuck = lambda j, host, now: cluster._stuck(p, lanes.get(p, "fake"), [p.job(j.id)], p.job(j.id),
                                                dict(state="running", where=f"8*{host}"), [cluster.cluster_dir(j)],
                                                now, lines.append)
    t0 = 1000.0
    j = job("7", ["node3", "node4"])
    assert stuck(j, "node3", t0) == ""
    assert stuck(j, "node3", t0 + 301) == "resubmitted" and cancelled == ["7"]
    assert p.job(j.id).status == "queued"
    assert any("submitted again on node4" in x for x in lines), lines
    assert not any("without node3" in x for x in lines), lines
    ln = lanes.resolved(p, p.job(j.id).params["lane"])
    monkeypatch.setattr(lanes, "submit", lambda ln_, script: "8")
    cluster._submit_script(p, ln, p.job(j.id), [p.job(j.id)])
    script = open(p.job(j.id).file(f"j{j.id:03d}_submit.sh"), encoding="utf-8").read()
    assert '#BSUB -m "node4"' in script and '-m "node3' not in script

    one = job("9", ["node5"])                                   # kept to one node: failed at once, not sent back
    assert stuck(one, "node5", t0) == ""
    assert stuck(one, "node5", t0 + 301) == "failed" and cancelled == ["7", "9"]
    one = p.job(one.id)
    err = p.summary_of(one)["error"]
    assert one.status == "failed" and "node5" in err and "choose other nodes" in err, err
    assert one.params["cluster_state"] == "failed" and not one.params.get("stuck_resubmits")
    two = job("11", ["node3", "node6"])                         # node3 already on the list: node6 now too - failed
    assert stuck(two, "node6", t0) == "" and stuck(two, "node6", t0 + 301) == "failed"
    assert "node3, node6" in p.summary_of(p.job(two.id))["error"] and cancelled[-1] == "11"
    assert [h["host"] for h in lanes.get(p, "fake")["avoid_hosts"]] == ["node3", "node5", "node6"]

    bad = job("13", ["node7", "node8"])                         # a lane problem found while stuck: the job
    real = lanes.resolved                                       # fails with the reason, the poll does not raise
    monkeypatch.setattr(lanes, "resolved", lambda *a, **k: (_ for _ in ()).throw(lanes.LaneError("node8 is gone")))
    assert stuck(bad, "node7", t0) == "" and stuck(bad, "node7", t0 + 301) == "failed"
    assert "node8 is gone" in p.summary_of(p.job(bad.id))["error"] and cancelled[-1] == "13"
    monkeypatch.setattr(lanes, "resolved", real)


def test_a_movie_job_with_other_nodes_ends_the_chain(tmp_path):
    """Movie jobs queued on each other on one lane go in one submission only when they may run on the same nodes: a
    Pick kept to other nodes than its MotionCtf ends the chain and is submitted on its own (it rode on the
    MotionCtf's nodes). Nodes of the lane's default count as the job's."""
    from celeris import pipeline as pl
    p, mc = _micrographs(tmp_path)
    lanes.save(p, _lane("lsf", hosts=["n1"]))
    m2 = pl.motion_job(p, p.job(mc.inputs[0]), pl.MotionSettings(apix=APIX, dose_total=40, figures="none"), "two")
    p.update_params(m2, lane=dict(name="fake"))                    # the lane's default nodes: n1
    p.set_status(m2, "queued")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=m2.id), dict(diameter_a=120.0), lane=dict(name="fake", hosts=["n2"]))
    assert [c.id for c in scheduler.movie_chain(p, m2)] == [m2.id, pk.id]          # (same lane: one process here)
    assert [c.id for c in cluster._chain(p, p.job(m2.id), 8)] == [m2.id]           # other nodes: alone
    p.update_params(p.job(pk.id), lane=dict(name="fake", hosts=["n1"]))
    assert [c.id for c in cluster._chain(p, p.job(m2.id), 8)] == [m2.id, pk.id]    # the same nodes: together
    p.update_params(p.job(pk.id), lane=dict(name="fake", hosts=[]))                # any node, over n1: not the same
    assert [c.id for c in cluster._chain(p, p.job(m2.id), 8)] == [m2.id]


@needs_device
def test_stuck_movie_parts_go_elsewhere(tmp_path, monkeypatch):
    """Parts of a split movie chain dispatched to a node that never starts them: they are cancelled and submitted
    again without that node, in one resubmission; the chain then finishes. Part 2 is taken as dispatched 4 s after
    part 1 (as on a loaded node, where the fake scheduler's bsub calls and watchers start seconds apart): the two then
    reach stuck_s at different polls, and each was sent again alone (stuck_resubmits 2) - now the parts not started
    on the node just left out go with the first. No wall-clock race: once they are sent again, stuck_s is raised, so
    a working node slow to start the runner (Python + torch on a loaded node) is never taken as stuck too."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane("lsf", movie_parts=2, stuck_s=8))
    monkeypatch.setenv("FAKE_SCHED_STUCK", "1")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none", region_filter=False), lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    first = [str(c) for c in p.job(pk.id).params["cluster_ids"]]
    assert len(first) == 2
    t0 = time.time()
    while not set(first) <= set(p.job(pk.id).params.get("cluster_late_parts") or {}):    # both running, not started
        assert time.time() - t0 < 120, p.job(pk.id).params
        cluster.poll(p, force=True, log=lambda *a: None)
        time.sleep(0.2)
    late = dict(p.job(pk.id).params["cluster_late_parts"])
    late[first[0]] = float(late[first[0]]) - 4.0
    cluster._note(p, [p.job(pk.id)], dict(cluster_late_parts=late))
    while not p.job(pk.id).params.get("stuck_resubmits"):
        assert time.time() - t0 < 120, p.job(pk.id).params
        cluster.poll(p, force=True, log=lambda *a: None)
        time.sleep(0.2)
    lanes.save(p, _lane("lsf", movie_parts=2, stuck_s=600))      # (avoid_hosts kept: lanes.KEPT)
    monkeypatch.delenv("FAKE_SCHED_STUCK")
    (pk,) = _follow(p, [pk.id], timeout=200)
    assert pk.status == "finished" and len(p.pick_table(pk)) == 4, p.summary_of(pk)
    assert {str(c) for c in pk.params["cluster_ids"]}.isdisjoint(first) and pk.params["stuck_resubmits"] == 1
    assert [h["host"] for h in lanes.get(p, "fake")["avoid_hosts"]] == ["fakenode1"]


@needs_device
def test_stop_cancels_on_the_cluster(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    cluster.poll(p, force=True, log=lambda *a: None)
    j = p.job(j.id)
    assert j.params["cluster_where"] == "pending in partition gpu (behind jobs with a higher priority)"
    scheduler.stop(p, j)
    j = p.job(j.id)
    assert j.status == "cancelled" and "cancelled" in p.summary_of(j)["error"]
    rec = json.load(open(os.path.join(os.environ["FAKE_SCHED_DIR"], f"{j.params['cluster_id']}.json"), encoding="utf-8"))
    assert rec["state"] == "CANCELLED"
    cluster.poll(p, force=True)                                      # no longer followed: stays cancelled
    assert p.job(j.id).status == "cancelled"


def test_a_jobs_gpus_setting_asks_the_cluster_for_that_many(tmp_path, monkeypatch):
    """A job whose gpus setting asks for several (any:n, a list, all) is submitted asking the cluster for that many GPUs
    on one node and the CPUs in proportion (the lane's cpus per its gpus); a chain asks for the most any of its jobs
    does; "auto", a ONE_GPU type and a CPU-only lane ask for the lane's; the node then runs it on that many (node_gpus)."""
    from celeris.project import Job

    def job(typ, g):
        j = Job.__new__(Job)
        j.type, j.params = typ, dict(gpus=g)
        return j
    ln = lanes.validate(_lane(kind="lsf", gpus=1, cpus=8))
    assert lanes.for_jobs(ln, [job("TomoReconstruct", "any:4")]) == dict(ln, gpus=4, cpus=32)
    assert lanes.for_jobs(ln, [job("Pick", "auto"), job("Extract", "0,1,3")])["gpus"] == 3
    assert lanes.for_jobs(ln, [job("TomoMotionCtf", "any:2"), job("TomoAlign", "auto"),
                               job("Polish", "any:3")]) == dict(ln, gpus=3, cpus=24)
    assert lanes.for_jobs(ln, [job("TomoExtract", "auto")]) == ln
    assert lanes.for_jobs(ln, [job("FilamentNet", "any:4")]) == ln                    # (scheduler.ONE_GPU)
    assert lanes.for_jobs(dict(ln, gpus=0), [job("Pick", "any:4")])["gpus"] == 0      # a CPU-only lane
    assert lanes.for_jobs(dict(ln, gpus=2, cpus=10), [job("Pick", "any:4")])["cpus"] == 20
    assert lanes.for_jobs(dict(ln, cpus=4), [job("Pick", "any:4")], own=dict(cpus=4))["cpus"] == 4   # the job's own
    assert lanes.for_jobs(ln, [job("Pick", "all")]) == ln                            # no survey: the lane's
    sv = dict(scheduler=dict(time=1.0, nodes=[dict(host="n1", state="ok", gpus=[dict(name="A5000")] * 4),
                                              dict(host="n2", state="ok", gpus=[dict(name="A5000")] * 2)]))
    assert lanes.for_jobs(dict(ln, gpu_survey=sv), [job("Pick", "all")])["gpus"] == 4
    assert cluster.node_gpus("TomoReconstruct", "any:4", 4) == "any:4"

    monkeypatch.setenv("FAKE_SCHED_PENDING", "60")
    p, mc = _micrographs(tmp_path)
    for kind, gres, ncpu in (("lsf", '#BSUB -gpu "num=4"', "#BSUB -n 32"),
                             ("slurm", "#SBATCH --gres=gpu:4", "#SBATCH --cpus-per-task=32")):
        lanes.save(p, _lane(kind=kind, gpus=1, cpus=8))
        pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none",
                                                                          region_filter=False, gpus="auto"), lane="fake")
        ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90, gpus="any:4"),
                                 lane="fake")
        assert [x.id for x in cluster.submit_ready(p, log=lambda *a: None)] == [pk.id, ex.id]
        text = open(p.job(pk.id).file(f"j{pk.id:03d}_submit.sh"), encoding="utf-8").read()
        assert gres in text and ncpu in text, text
        assert p.job(pk.id).params["cluster_gpus"] == p.job(ex.id).params["cluster_gpus"] == 4
        scheduler.stop(p, p.job(pk.id))                                  # (the chain with it)
        assert p.job(pk.id).status == p.job(ex.id).status == "cancelled"


def _micrographs(tmp_path, n=2):
    """A project with a lane, n movies and a finished MotionCtf job of synthetic micrographs (dark blobs)."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    rng = np.random.default_rng(0)
    movies = []
    for k in range(n):
        f = tmp_path / "raw" / f"m{k}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(rng.bytes(4096))
        movies.append(str(f))
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    imp = p.import_movies(movies)
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    ctf = pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {})
    yy, xx = np.mgrid[:512, :512]
    for mid in p.movies()["id"]:
        img = 1.5 * rng.standard_normal((512, 512)).astype(np.float32)
        for x, y in rng.uniform(80, 430, (12, 2)):
            img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 15.0 ** 2)).astype(np.float32)
        path = mc.per_movie("Micrographs", p.movie(mid), ".mrc")
        p.write_mrc(path, img, APIX, "float16")
        p.add_micrograph(mc, mid, path, APIX, img.shape, ctf)
    pl.finish(p, mc)
    return p, mc


@needs_device
def test_movie_chain_runs_as_one_cluster_job(tmp_path):
    """Pick -> Extract queued on a lane: one submission, both jobs run in one process on the node, and their
    per-micrograph rows (picks, particle chunks) come into the project's catalog."""
    p, mc = _micrographs(tmp_path)
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none", region_filter=False), lane="fake")
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90), lane="fake")
    sub = cluster.submit_ready(p, log=lambda *a: None)
    assert [x.id for x in sub] == [pk.id, ex.id]
    assert p.job(ex.id).params["cluster_id"] == p.job(pk.id).params["cluster_id"]
    pk, ex = _follow(p, [pk.id, ex.id], timeout=240)
    assert pk.status == ex.status == "finished", (p.summary_of(pk), p.summary_of(ex))
    assert len(p.pick_table(pk)) == 2 and len(p.particles(ex)) > 0
    assert p.particles(ex)["stack"].map(lambda s: os.path.exists(p.abs(s))).all()


@needs_device
def test_pack_puts_jobs_ready_together_in_one_cluster_job(tmp_path):
    """Lane pack: jobs that do not wait for each other (and a job queued on one of them) go in one submission, up to
    the lane's chain; a failed one stops only the job queued on it, the others run; pack off: one submission each."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(pack=True, chain=5))
    assert lanes.get(p, "fake")["pack"] is True
    r, broken = _refinement(p), _refinement(p, seed=1)
    for f in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):
        os.remove(broken.find(f))
    a = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    bad = scheduler.queue_job(p, "VolumeTools", dict(map=broken.id), dict(operation="flip_hand"), lane="fake")
    on_bad = scheduler.queue_job(p, "MaskCreate", dict(map=bad.id), {}, lane="fake")
    b = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    on_b = scheduler.queue_job(p, "MaskCreate", dict(map=b.id), {}, lane="fake")
    extra = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    sub = cluster.submit_ready(p, log=lambda *a: None)
    ids = [a.id, bad.id, on_bad.id, b.id, on_b.id]
    assert [x.id for x in sub][:5] == ids                                  # (chain 5: extra its own)
    cid = lambda j: p.job(j.id).params.get("cluster_id")
    assert len({cid(p.job(i)) for i in ids}) == 1 and cid(extra) != cid(a)
    jobs = _follow(p, ids + [extra.id], timeout=300)
    st = {j.id: j.status for j in jobs}
    assert st[bad.id] == st[on_bad.id] == "failed", [(j.name, p.summary_of(j).get("error")) for j in jobs]
    assert st[a.id] == st[b.id] == st[on_b.id] == st[extra.id] == "finished", \
        [(j.name, p.summary_of(j).get("error")) for j in jobs]
    assert "not started" in p.summary_of(p.job(on_bad.id))["error"]

    lanes.save(p, _lane())                                                 # pack off: side by side
    c1 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    c2 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    assert cid(c1) and cid(c2) and cid(c1) != cid(c2)
    _follow(p, [c1.id, c2.id], timeout=200)


HOLD_HOOK = """import os, time
if os.environ.get("CELERIS_TEST_HOLD"):        # (test_cluster: a MaskCreate that runs until the test lets it go)
    import celeris.masking as _m
    _run = _m.run_mask

    def run_mask(project, job, *a, **k):
        with open(os.path.join(job.path, "j%03d_run.log" % job.id), "a", encoding="utf-8") as f:
            f.write("2026-11-09 10:00:00 -0700 held by the test\\n")
        t0 = time.time()
        while not os.path.exists(os.environ["CELERIS_TEST_HOLD"]) and time.time() - t0 < 240:
            time.sleep(0.2)
        return _run(project, job, *a, **k)
    _m.run_mask = run_mask
"""


@needs_device
def test_a_packed_job_that_fails_is_failed_while_its_submission_runs(tmp_path):
    """A cluster case (LSF, lane pack): a TomoRefine3D failed after 17 s in a submission of 14 jobs, and the dashboard
    showed it "running" with another job's log line and the node's GPU use for as long as the others ran. The
    node marks the job's end and publishes it at once, the next poll fails it (and the job queued on it, "not
    started") while the submission still runs, the job the node runs now shows its own log line, and the one after
    it waits in the submission - in the catalog and in the dashboard's job list."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(HOLD_HOOK, encoding="utf-8")
    release = tmp_path / "release"
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf", pack=True, chain=5, setup=f"export PYTHONPATH={hook}:{REPO}\n"
                        f"export CELERIS_DEVICE=cpu\nexport CELERIS_TEST_HOLD={release}"))
    r, broken = _refinement(p), _refinement(p, seed=1)
    for f in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):
        os.remove(broken.find(f))
    bad = scheduler.queue_job(p, "VolumeTools", dict(map=broken.id), dict(operation="flip_hand"), lane="fake")
    on_bad = scheduler.queue_job(p, "MaskCreate", dict(map=bad.id), {}, lane="fake")
    held = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    last = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    ids = [bad.id, on_bad.id, held.id, last.id]
    assert [x.id for x in cluster.submit_ready(p, log=lambda *a: None)] == ids
    head = p.job(bad.id)
    t0 = time.time()
    try:
        while time.time() - t0 < 180:
            cluster.poll(p, force=True, log=lambda *a: None)
            if p.job(bad.id).status != "running" and "held by the test" in (p.job(held.id).params.get("cluster_where")
                                                                            or ""):
                break
            time.sleep(0.4)
        assert not os.path.exists(os.path.join(cluster.cluster_dir(head), "exit.json"))    # the submission still runs
        st = {i: p.job(i).status for i in ids}
        assert st == {bad.id: "failed", on_bad.id: "failed", held.id: "running", last.id: "running"}, \
            (st, open(cluster.cluster_log(head), encoding="utf-8").read()[-1500:])
        err = p.summary_of(p.job(bad.id))["error"]
        assert "ended on the node without finishing" not in err and p.job(bad.id).params["cluster_error"] == err
        assert p.job(bad.id).params.get("run_finished") and "cluster_node_ended" not in p.job(bad.id).params
        assert "not started" in p.summary_of(p.job(on_bad.id))["error"]
        hp, lp = p.job(held.id).params, p.job(last.id).params
        assert "held by the test" in hp["cluster_where"] and not hp.get("cluster_waiting")
        assert lp.get("cluster_waiting") and lp["cluster_where"].startswith(f"waiting for {p.job(held.id).name}")
        c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
        rows = {x["name"]: x for x in c.get("/api/project").json()["jobs"]}
        assert rows[p.job(bad.id).name]["status"] == "failed"
        assert "held by the test" in rows[p.job(held.id).name]["cluster"]["where"]
        assert rows[p.job(last.id).name]["cluster"]["waiting"] is True
    finally:
        release.write_text("go", encoding="utf-8")
    jobs = _follow(p, ids, timeout=240)
    assert [j.status for j in jobs] == ["failed", "failed", "finished", "finished"], \
        [(j.name, p.summary_of(j).get("error")) for j in jobs]
    assert p.summary_of(p.job(bad.id))["error"] == err                     # (the end of the submission keeps it)


@needs_device
def test_jobs_queued_on_each_other_run_as_one_cluster_job(tmp_path, monkeypatch):
    """A job and the job queued on it, on the same lane with the same resources: one submission, run one after the
    other on the node (lane chain: at most that many; two jobs queued on one end the chain: they run side by side);
    when the first fails the second is not started and fails with the reason."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    vt = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    m1 = scheduler.queue_job(p, "MaskCreate", dict(map=vt.id), {}, lane="fake")
    other = scheduler.queue_job(p, "MaskCreate", dict(map=vt.id), {}, lane=dict(name="fake", cpus=2))   # resources
    vt2 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    b1 = scheduler.queue_job(p, "MaskCreate", dict(map=vt2.id), {}, lane="fake")
    b2 = scheduler.queue_job(p, "MaskCreate", dict(map=vt2.id), {}, lane="fake")
    sub = cluster.submit_ready(p, log=lambda *a: None)
    assert [x.id for x in sub] == [vt.id, m1.id, vt2.id]                  # (b1 / b2 branch off vt2: their own)
    cid = lambda j: p.job(j.id).params.get("cluster_id")
    assert cid(vt) == cid(m1) != cid(vt2) and p.job(other.id).status == "queued"
    jobs = _follow(p, [vt.id, m1.id, other.id, vt2.id, b1.id, b2.id], timeout=300)
    assert all(j.status == "finished" for j in jobs), [(j.name, p.summary_of(j).get("error")) for j in jobs]
    assert cid(b1) != cid(b2) and cid(other) != cid(m1) and p.job(m1.id).find("mask.mrc")
    log = open(cluster.cluster_log(p.job(vt.id)), encoding="utf-8").read()
    assert f"{p.job(m1.id).name}: finished in" in log

    monkeypatch.setattr(cluster, "SETTLE_S", 1.5)                         # jobs still being queued: wait
    vt5 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    assert cluster.submit_ready(p, log=lambda *a: None) == []
    m5 = scheduler.queue_job(p, "MaskCreate", dict(map=vt5.id), {}, lane="fake")
    time.sleep(1.6)
    assert [x.id for x in cluster.submit_ready(p, log=lambda *a: None)] == [vt5.id, m5.id]
    monkeypatch.setattr(cluster, "SETTLE_S", 0.0)
    _follow(p, [vt5.id, m5.id], timeout=200)

    va = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    vb = scheduler.queue_job(p, "VolumeTools", dict(map=va.id), dict(operation="flip_hand"), lane="fake")
    vc = scheduler.queue_job(p, "VolumeTools", dict(map=vb.id, reference=va.id), dict(operation="align"), lane="fake")
    assert [x.id for x in cluster._chain(p, p.job(va.id), 8)] == [va.id, vb.id, vc.id]   # (vc also names va)
    for x in (va, vb, vc):
        scheduler.cancel(p, x)

    lanes.save(p, _lane(chain=1))                                          # one job per submission
    vt3 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    m3 = scheduler.queue_job(p, "MaskCreate", dict(map=vt3.id), {}, lane="fake")
    assert [x.id for x in cluster.submit_ready(p, log=lambda *a: None)] == [vt3.id]
    lanes.save(p, _lane())
    _follow(p, [vt3.id, m3.id], timeout=200)

    for f in ("half1_unfil.mrc", "half2_unfil.mrc", "map.mrc"):            # the first one fails on the node
        os.remove(r.find(f))
    vt4 = scheduler.queue_job(p, "VolumeTools", dict(map=r.id), dict(operation="flip_hand"), lane="fake")
    m4 = scheduler.queue_job(p, "MaskCreate", dict(map=vt4.id), {}, lane="fake")
    vt4, m4 = _follow(p, [vt4.id, m4.id], timeout=200)
    assert vt4.status == m4.status == "failed" and cid(vt4) == cid(m4)
    assert "not started" in p.summary_of(m4)["error"] and vt4.name in p.summary_of(m4)["error"]


@needs_device
def test_movie_chain_in_parts(tmp_path, monkeypatch):
    """movie_parts: a Pick -> Extract chain as several cluster jobs at once, each on its share of the micrographs;
    their rows come in as they go, the part that ends last finishes the jobs (every micrograph's picks and
    particles); a part the cluster loses fails the chain and the other parts are cancelled."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=5)
    lanes.save(p, _lane(movie_parts=3))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=120.0, figures="none", region_filter=False), lane="fake")
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90), lane="fake")
    sub = cluster.submit_ready(p, log=lambda *a: None)
    assert [x.id for x in sub] == [pk.id, ex.id]
    cids = p.job(pk.id).params["cluster_ids"]
    assert len(cids) == 3 and len(set(cids)) == 3 and p.job(ex.id).params["cluster_ids"] == cids
    shares = [json.load(open(os.path.join(cluster.part_dir(p.job(pk.id), k), "movies.json"), encoding="utf-8"))["movies"]
              for k in range(3)]
    assert sorted(sum(shares, [])) == sorted(p.movies()["id"].tolist())
    pk, ex = _follow(p, [pk.id, ex.id], timeout=300)
    assert pk.status == ex.status == "finished", (p.summary_of(pk), p.summary_of(ex))
    assert len(p.pick_table(pk)) == 5 and p.summary_of(ex)["micrographs"] == 5 and len(p.particles(ex)) > 0
    d = cluster.cluster_dir(pk)
    assert json.load(open(os.path.join(d, "exit.json"), encoding="utf-8"))["parts"] == 3 and os.path.exists(os.path.join(d, "finish.claim"))
    assert all(os.path.exists(os.path.join(cluster.part_dir(pk, k), "done.json")) for k in range(3))

    monkeypatch.setenv("FAKE_SCHED_PENDING", "3")                      # a part lost on the cluster
    ex2 = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=80), lane="fake")
    cluster.submit_ready(p, log=lambda *a: None)
    cids = p.job(ex2.id).params["cluster_ids"]
    from celeris import monitor
    (ln,) = monitor.cluster_jobs(p)                                    # one row per part, pending
    assert [r["job"].endswith(f"(part {k + 1} of 3)") and r["cluster_id"] == cids[k]
            for k, r in enumerate(ln["jobs"])] == [True] * 3
    lanes.cancel(lanes.get(p, "fake"), cids[1])
    (ex2,) = _follow(p, [ex2.id], timeout=120)
    assert ex2.status == "failed" and "part 2 of 3" in p.summary_of(ex2)["error"], p.summary_of(ex2)
    ok = [json.load(open(os.path.join(cluster.part_dir(ex2, k), "exit.json"), encoding="utf-8"))["ok"] for k in (0, 2)]
    assert ok == [True, True] and not os.path.exists(os.path.join(cluster.part_dir(ex2, 1), "exit.json"))
    shares = [json.load(open(os.path.join(cluster.part_dir(ex2, k), "movies.json"), encoding="utf-8"))["movies"] for k in range(3)]
    with p._db() as c:
        rows = {r[0] for r in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (ex2.id,))}
    assert rows == set(shares[0]) | set(shares[2])                        # their particles are kept
    again = scheduler.queue_rerun(p, ex2)                                 # run again: only part 2's movies
    monkeypatch.setenv("FAKE_SCHED_PENDING", "0.3")
    assert cluster._split(p, [again], 3) is None or sorted(sum(cluster._split(p, [again], 3), [])) == sorted(shares[1])
    (again,) = _follow(p, [again.id], timeout=200)
    assert again.status == "finished" and p.summary_of(again)["micrographs"] == 5, p.summary_of(again)


@needs_device
def test_python_api_with_a_lane(tmp_path):
    import celeris as cel
    from celeris import api
    prj = api.open(str(tmp_path / "prj"), create=True)
    lanes.save(prj.store, _lane())
    r = _refinement(prj.store)
    m = prj.mask_create(map=r.id, lane="fake", log=False, timeout=180)       # submitted and followed by wait()
    assert m.status == "finished" and m.params["cluster_lane"] == "fake" and m.mask()[0].shape == (N,) * 3
    h = prj.run("MaskCreate", map=r.id, lane=dict(name="fake", cpus=2), wait=False)
    assert h.params["lane"] == dict(name="fake", cpus=2)
    assert h.wait(log=False, timeout=180).status == "finished"
    with pytest.raises(ValueError):
        prj.run("MaskCreate", map=r.id, lane="fake", inline=True)
    assert cel is not None


@needs_device
def test_lane_test_reports_the_node(tmp_path):
    p = Project(str(tmp_path / "prj"))
    tid = cluster.test_lane(p, _lane())
    t0 = time.time()
    while time.time() - t0 < 120:
        st = cluster.test_state(p, tid)
        if st["state"] in ("finished", "failed"):
            break
        time.sleep(0.5)
    assert st["state"] == "finished", st
    assert st["result"]["python"] == sys.version.split()[0] and st["result"]["env"]["SLURM_JOB_ID"]
    bad = cluster.test_lane(p, _lane(name="broken", submit="false {script}"))
    assert cluster.test_state(p, bad)["state"] == "failed"


def test_ingest_keeps_a_stopped_job_stopped(tmp_path):
    """A node's catalog copy taken in after the user stopped the job: the job stays cancelled; its parameters come
    in, this machine's own keys (lane, cluster_*) stay."""
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("MaskCreate", dict(lane=dict(name="x")), [], "a")
    p.update_params(j, run_device="cluster", cluster_id="77", cluster_state="running")
    p.set_status(j, "running")
    snap = str(tmp_path / "snap.db")
    cluster._copy_catalog(p.db_path, snap)
    import sqlite3
    c = sqlite3.connect(snap)
    prm = json.loads(c.execute("SELECT params FROM jobs WHERE id=?", (j.id,)).fetchone()[0])
    prm.update(threshold=0.3, cluster_id="bogus", lane=None)
    c.execute("UPDATE jobs SET status='finished', params=? WHERE id=?", (json.dumps(prm), j.id))
    c.commit()
    c.close()
    p.set_status(p.job(j.id), "cancelled", dict(error="stopped by the user"))
    assert cluster.ingest(p, [j.id], snap, final=True) == {}
    j = p.job(j.id)
    assert j.status == "cancelled" and j.params["threshold"] == 0.3 and j.params["cluster_id"] == "77" \
        and j.params["lane"] == dict(name="x")


def test_live_stage_jobs_keep_their_lane(tmp_path):
    from celeris import livesession as ls
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    m = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane=dict(name="fake", gpus=1))
    p.set_status(m, "finished", {})
    j = ls._like(p, p.job(m.id))
    assert j.status == "queued" and j.params["lane"] == dict(name="fake", gpus=1)
    assert ls.OPTIONS["refine"]["lane"] == "" and "lane" in ls.HELP


def test_a_final_catalog_copy_read_short_is_read_again(tmp_path, monkeypatch):
    """The node's final progress.db read through a network mount (sshfs) whose cached file size cut the just-replaced
    file short is not a failure at once: it is read again at the next polls (FINAL_READ_S), then the job fails."""
    prj = Project(str(tmp_path / "prj"))
    j = prj.new_job("Select", {}, [], "x")
    prj.set_status(j, "running")
    d = os.path.join(j.path, "cluster")
    os.makedirs(d)
    with open(os.path.join(d, "exit.json"), "w", encoding="utf-8") as f:
        json.dump(dict(ok=True, error="", host="node1", time=time.time()), f)
    with open(os.path.join(d, "progress.db"), "wb") as f:
        f.write(b"SQLite format 3\0" + b"\0" * 100)            # a copy cut short
    cluster._final_unread.clear()
    assert cluster._finish(prj, [j], d, False, log=lambda *a: None) is False
    assert prj.job(j.id).status == "running"                  # not failed yet: read again later
    monkeypatch.setattr(cluster, "FINAL_READ_S", 0.0)
    assert cluster._finish(prj, [j], d, False, log=lambda *a: None) is True
    assert prj.job(j.id).status == "failed" and "could not be read" in prj.summary_of(j)["error"]


# ------------------------------------------------------------------------------------------------- failures found by audit
def test_a_scheduler_command_gone_from_the_path_is_not_jobs_lost(tmp_path):
    """"bash: squeue: command not found" (a login whose PATH lost the scheduler) matched "not found" = the cluster does
    not know these jobs: every job on the lane was failed as lost after the grace time, and went on running there."""
    lane = lanes.validate(_lane(status="no_such_program_xyz {ids}", final="no_such_program_xyz {ids}"))
    with pytest.raises(lanes.LaneError, match="could not ask"):
        lanes.status(lane, ["12"])
    assert lanes._unknown_ids("slurm_load_jobs error: Invalid job id specified") and lanes._unknown_ids("Job <5> is not found")


def test_the_job_script_tells_the_job_its_memory_request():
    """The script exports the memory it asks the scheduler for (CELERIS_HOST_GB, read by gpu.requested_memory): on a
    cluster without a memory cgroup the job sized its host memory from the whole node. Before the lane's own setup
    lines (they may set another); nothing when the script names no memory."""
    def script(lane):
        lane = lanes.validate(lane)
        return lanes.render(lanes.template_of(lane), lanes.values(lane, "run", "j", "/p/l.log", "/p"))
    for kind in ("slurm", "lsf", "pbs", "sge"):
        s = script(_lane(kind=kind, cpus=8, mem_gb=48, setup="export MINE=1"))
        assert "export CELERIS_HOST_GB=48\n" in s and s.index("CELERIS_HOST_GB") < s.index("export MINE=1"), kind
    assert "export CELERIS_HOST_GB=30\n" in script(_lane(cpus=8, mem_gb=64, mem_per_cpu_gb=3.75))
    bare = "\n".join(ln for ln in lanes.SLURM.splitlines() if "{mem" not in ln) + "\n"
    assert "CELERIS_HOST_GB" not in script(_lane(mem_gb=48, template=bare))


def test_pbs_with_job_history_says_how_a_finished_job_ended(monkeypatch):
    """PBS with job history kept: qstat -f of a finished job exits non-zero with "Job has finished, use -x or -H ...".
    That was read as "the cluster cannot be asked", so the history (qstat -x -f) was never read and a job the
    cluster killed (no exit.json) stayed running for ever."""
    lane = lanes.normalize(dict(name="p", kind="pbs"))
    monkeypatch.setattr(lanes, "require_approved", lambda lane: None)
    asked = []

    def run(cmd, **k):
        asked.append(cmd)
        if " -x " in f" {cmd} ":
            return 0, "Job Id: 4711.pbs01\n    job_state = F\n    Exit_status = -29\n\n", ""
        return 35, "", "qstat: 4711.pbs01 Job has finished, use -x or -H to obtain historical job information\n"
    monkeypatch.setattr(lanes, "run_cmd", run)
    got = lanes.status(lane, ["4711"])
    assert got["4711"]["state"] == "failed" and len(asked) == 2, (got, asked)
    assert not lanes._unknown_ids("bash: qstat: command not found")


def test_a_node_path_with_a_space_is_quoted(tmp_path):
    d = tmp_path / "a b"
    d.mkdir()
    s = d / "x.sh"
    s.write_text("#!/bin/bash\n", encoding="utf-8")
    lane = lanes.validate(_lane(submit="test -f {script_node} && echo Submitted batch job 7"))
    assert lanes.submit(lane, str(s)) == "7"


def test_movie_parts_with_a_class2d_behind_them(tmp_path, monkeypatch):
    """A rerun of a split movie chain with a Class2D queued behind it: asking the Class2D for its per-movie rows raised
    KeyError after the job was claimed, and the job stayed "running" with nothing behind it, for ever."""
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    p, mc = _micrographs(tmp_path, n=4)
    lanes.save(p, _lane(movie_parts=2, chain=4))
    pk = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=120.0, region_filter=False), [mc], "pp")
    ids = [int(i) for i in p.movies()["id"]]
    p.add_picks(pk, ids[0], dict(xy_a=np.zeros((1, 2))), np.ones(1, bool), 0.0)
    p.set_status(pk, "finished", {})
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=120.0, raw_box=90), lane="fake")
    with p._db() as c:
        c.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", (ex.id, ids[0], "particles", "x", 1, 90, 2.0, 0.0))
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), {}, lane="fake")
    assert sorted(sum(cluster._split(p, [p.job(ex.id), p.job(c2.id)], 2), [])) == ids[1:]

    def broken(*a, **k):                                # anything else going wrong there
        raise KeyError("x")
    monkeypatch.setattr(cluster, "_split", broken)
    cluster.submit(p, ex, log=lambda *a: None)
    assert p.job(ex.id).status == "failed" and "KeyError" in p.summary_of(ex)["error"]


def test_a_movie_job_on_another_lane_is_not_taken_into_the_chain(tmp_path):
    """A local MotionCtf took the Pick job the user queued on a cluster lane into its own process."""
    from celeris import pipeline as pl
    p, mc = _micrographs(tmp_path)
    m2 = pl.motion_job(p, p.job(mc.inputs[0]), pl.MotionSettings(apix=APIX, dose_total=40, figures="none"), "two")
    p.set_status(m2, "queued")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=m2.id), dict(diameter_a=120.0), lane="fake")
    assert [c.id for c in scheduler.movie_chain(p, m2)] == [m2.id]
    p.update_params(p.job(pk.id), lane=None)
    assert [c.id for c in scheduler.movie_chain(p, m2)] == [m2.id, pk.id]


def test_jobs_waiting_in_a_submission_say_so(tmp_path):
    """Three jobs in one submission are all marked running when it is made; while the node runs the first, the others
    read "waiting for <first> in the same cluster job", then the next one is the running one."""
    p = Project(str(tmp_path / "prj"))
    js = [p.new_job("MaskCreate", {}, [], f"m{k}") for k in range(3)]
    ids = [j.id for j in js]
    for j in js:
        p.set_status(j, "running")
        p.update_params(p.job(j.id), run_device="cluster", cluster_lane="fake", cluster_head=ids[0], cluster_chain=ids,
                        cluster_id="77")
    group = [p.job(i) for i in ids]
    cluster._note(p, group, dict(cluster_state="running", cluster_where="running on node12"))
    w = [p.job(i).params.get("cluster_where") for i in ids]
    assert w[0] == "running on node12" and w[1] == w[2] == f"waiting for {js[0].name} in the same cluster job 77"
    assert p.job(ids[1]).params.get("cluster_waiting") and not p.job(ids[0]).params.get("cluster_waiting")
    p.set_status(p.job(ids[0]), "finished", {})
    cluster._note(p, [p.job(i) for i in ids[1:]], dict(cluster_state="running", cluster_where="running on node12"))
    assert p.job(ids[1]).params["cluster_where"] == "running on node12" and not p.job(ids[1]).params.get("cluster_waiting")
    assert p.job(ids[2]).params["cluster_where"] == f"waiting for {js[1].name} in the same cluster job 77"


def _parts_job(p, n=2):
    """A job running on the cluster as n parts."""
    j = p.new_job("Pick", dict(micrographs=0), [], "parts")
    p.set_status(j, "running")
    p.update_params(j, run_device="cluster", cluster_lane="fake", cluster_head=j.id, cluster_chain=[j.id],
                    cluster_id="1", cluster_ids=[str(k + 1) for k in range(n)], lane=dict(name="fake"))
    for k in range(n):
        os.makedirs(cluster.part_dir(j, k), exist_ok=True)
    return p.job(j.id)


def _poll_parts(p, j, states, now):
    lane = lanes.get(p, "fake")
    return cluster._poll_parts(p, lane, [p.job(j.id)], p.job(j.id), states, "", now, lambda *a: None)


def test_a_part_dispatched_late_is_not_stuck_at_once(tmp_path, monkeypatch):
    """The first part started in its first minute; the second, pending for hours, was seen running before its Python
    had started: the stuck clock was the first part's, so its healthy node went on the avoid list and it was cancelled."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    j = _parts_job(p)
    run = lambda c: dict(state="running", where=f"8*node{c}")
    t0 = 1000.0
    _poll_parts(p, j, {"1": run(1), "2": dict(state="pending")}, t0)
    open(os.path.join(cluster.part_dir(j, 0), "started.json"), "w", encoding="utf-8").close()
    _poll_parts(p, j, {"1": run(1), "2": dict(state="pending")}, t0 + 100)
    _poll_parts(p, j, {"1": run(1), "2": run(2)}, t0 + 7200)
    assert lanes.get(p, "fake")["avoid_hosts"] == [] and p.job(j.id).params["cluster_ids"] == ["1", "2"]

    monkeypatch.setattr(lanes, "cancel", lambda *a: "")               # and when it really is stuck, it still goes
    monkeypatch.setattr(cluster, "_submit_script", lambda *a: "3")
    _poll_parts(p, j, {"1": run(1), "2": run(2)}, t0 + 7200 + cluster.STUCK_S + 1)
    assert [h["host"] for h in lanes.get(p, "fake")["avoid_hosts"]] == ["node2"]
    assert p.job(j.id).params["cluster_ids"] == ["1", "3"]


def test_parts_that_all_ended_and_finished_nothing_fail(tmp_path):
    """Two parts ending together on a network mount, each not yet seeing the other's done.json: neither finishes the
    jobs, no failure either: "running" for ever."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _parts_job(p)
    for k in range(2):
        cluster._write_json(os.path.join(cluster.part_dir(j, k), "exit.json"), dict(ok=True, host="n"))
    assert _poll_parts(p, j, {}, 1000.0) != "failed"
    assert _poll_parts(p, j, {}, 1000.0 + cluster.GRACE_S / 2) != "failed" and p.job(j.id).status == "running"
    assert _poll_parts(p, j, {}, 1000.0 + cluster.GRACE_S + 1) == "failed"
    assert "none finished the jobs" in p.summary_of(j)["error"]


def test_a_part_is_judged_only_on_what_the_cluster_says(tmp_path, monkeypatch):
    """A poll that did not ask the cluster (poll_s) judged a part gone 20 s after it left the list, not GRACE_S (its
    exit.json on its way through NFS caches), so the chain could fail as it finished; and a part listed again (a query
    that missed it, requeued) still counted as lost."""
    monkeypatch.setattr(cluster, "GRACE_S", 90.0)
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    j = _parts_job(p)
    cluster._write_json(os.path.join(cluster.part_dir(j, 0), "exit.json"), dict(ok=True, host="n"))
    _poll_parts(p, j, {}, 1000.0)                                     # part 2 not listed
    assert "2" in p.job(j.id).params["cluster_gone_parts"]
    assert _poll_parts(p, j, None, 1030.0) != "failed" and p.job(j.id).status == "running"   # not asked: nothing known
    assert _poll_parts(p, j, {"2": dict(state="running", where="n2")}, 1040.0) != "failed"   # listed again
    assert "2" not in p.job(j.id).params["cluster_gone_parts"]
    _poll_parts(p, j, {}, 1050.0)
    assert _poll_parts(p, j, {}, 1100.0) != "failed"
    assert _poll_parts(p, j, {}, 1141.0) == "failed" and "part 2 of 2" in p.summary_of(j)["error"]


def test_stopped_while_being_submitted_is_cancelled_there(tmp_path, monkeypatch):
    """Stop during the submission had no cluster id to cancel: the job read cancelled and ran on the cluster, followed by
    nobody."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane())
    r = _refinement(p)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    gone = []

    def sub(lane, script):
        scheduler.stop(p, j)
        return "77"
    monkeypatch.setattr(lanes, "submit", sub)
    monkeypatch.setattr(lanes, "cancel", lambda lane, cid: gone.append(cid))
    cluster.submit(p, j, log=lambda *a: None)
    assert p.job(j.id).status == "cancelled" and gone == ["77"]


def test_rethreshold_of_a_cluster_job_is_not_a_cluster_job(tmp_path, monkeypatch):
    """The new Pick job copied the old one's parameters, cluster keys too, while it ran here: poll followed it, emptied
    its catalog rows from the old job's copy (a finished Pick job without picks), and nothing could end it if it died."""
    from celeris import pipeline as pl
    p, mc = _micrographs(tmp_path)
    ids = [int(i) for i in p.movies()["id"]]
    pk = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=120.0, region_filter=False), [mc], "pp")
    for m in ids:
        p.add_picks(pk, m, dict(xy_a=np.ones((3, 2)), score=np.ones(3), local_std=np.ones(3), local_mean=np.zeros(3)),
                    np.ones(3, bool), 0.1)
    pl.finish(p, pk)
    pk = p.job(pk.id)
    p.update_params(pk, run_device="cluster", cluster_head=pk.id, cluster_lane="fake", cluster_id="1", run_gpus=[0])
    os.makedirs(cluster.cluster_dir(pk), exist_ok=True)
    cluster._write_json(os.path.join(cluster.cluster_dir(pk), "exit.json"), dict(ok=True, host="n"))
    cluster._copy_catalog(p.db_path, os.path.join(cluster.cluster_dir(pk), "progress.db"))
    real = pl.finish

    def finish(project, job, *a, **k):
        cluster.poll(project, force=True, log=lambda *a: None)        # the dashboard's queue, at any moment
        return real(project, job, *a, **k)
    monkeypatch.setattr(pl, "finish", finish)
    new = pl.rethreshold(p, pk, threshold=0.5)
    assert new.params.get("run_device") != "cluster" and not [k for k in new.params if k.startswith("cluster_")]
    assert len(p.pick_table(new)) == len(ids) and p.job(new.id).status == "finished"


@needs_device
def test_a_stray_folder_of_the_same_number_is_not_the_job(tmp_path):
    """A cluster case: a RebalanceViews ran on a node and made Select 021 in its catalog copy (never ingested); the
    dashboard's next job got 021 too and its node opened jobs/021_select_... by number prefix (no catalog.db there).
    Checked: the node makes no jobs, numbers skip folders on disk, the node finds its folder by its catalog copy."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    r = _refinement(p)
    stray = os.path.join(p.root, "jobs", f"{r.id + 1:03d}_select_stray")
    os.makedirs(stray)
    j = scheduler.queue_job(p, "MaskCreate", dict(map=r.id), {}, lane="fake")
    assert j.id == r.id + 2                                          # past the folder no row names
    os.makedirs(os.path.join(p.root, "jobs", f"{j.id:03d}_select_other", "cluster"))   # same number, no catalog copy
    (j,) = _follow(p, [j.id])
    assert j.status == "finished", open(cluster.cluster_log(j), encoding="utf-8").read()[-800:]
    for typ, ins, st in (("RebalanceViews", dict(particles=r.id), {}), ("MapScore", dict(particles=r.id, map=r.id),
                                                                         dict(auto_select=True))):
        with pytest.raises(ValueError):
            scheduler.queue_job(p, typ, ins, st, lane="fake")


def test_job_numbers_skip_folders_past_999(tmp_path):
    """Job folders are f"{n:03d}_...": past job 999 the number has four digits, and a stray jobs/1000_ folder must
    still push the next number past it (the check read only the first three characters: '100' + '0' is no '_')."""
    p = Project(str(tmp_path / "prj"))
    with p._db() as c:                                   # a catalog at job 999 (a long Live session's project)
        c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)", (999, "MaskCreate", "999_maskcreate", "", "{}", "[]",
                                                                  "finished", 0.0, 0.0))
    os.makedirs(os.path.join(p.root, "jobs", "1000_select_stray"))
    j = p.new_job("MaskCreate", {}, [], "a")
    assert j.id == 1001 and j.name.startswith("1001_"), j.name


def test_no_job_made_on_a_node_copy(tmp_path, monkeypatch):
    p = Project(str(tmp_path / "prj"))
    p.new_job("MaskCreate", {}, [], "a")
    db = str(tmp_path / "copy.db")
    import shutil
    shutil.copyfile(os.path.join(p.root, "project.db"), db)
    monkeypatch.setenv("CELERIS_CATALOG", db)
    monkeypatch.setenv("CELERIS_CATALOG_ROOT", p.root)
    q = Project(p.root)
    assert q.remote
    with pytest.raises(RuntimeError):
        q.new_job("Select", {}, [], "b")


def test_a_rerun_of_a_now_local_job_runs_here(tmp_path):
    """A RebalanceViews that ran on a lane before it was made LOCAL_ONLY: its copy runs on this machine, and a queued
    one still carrying the lane is not submitted."""
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane("lsf"))
    j = p.new_job("RebalanceViews", dict(lane=dict(name="fake")), [], "old")
    assert cluster.lane_of(j) is None
    m = p.new_job("MaskCreate", dict(lane=dict(name="fake")), [], "m")
    assert cluster.lane_of(m) == dict(name="fake")


def test_code_mismatch_names_both_installations():
    """A lane whose setup points the node at another Celeris (EMPIAR-13411 034: PYTHONPATH to an older checkout) is
    said in the run log and the summary; the same code, or nothing to compare, says nothing."""
    from celeris.cluster import code_mismatch
    dash = dict(commit="48f0fb1a" + "0" * 32, path="/a/celeris")
    assert code_mismatch(dash, dict(commit=dash["commit"], path="/elsewhere/celeris")) == ""
    w = code_mismatch(dash, dict(commit="26e40105" + "0" * 32, path="/b/code_other/celeris"))
    assert "26e4010" in w and "48f0fb1" in w and "/b/code_other/celeris" in w and "lane" in w
    assert code_mismatch(dict(commit="", path="/a/celeris"), dict(commit="", path="/a/celeris/")) == ""
    assert "copy without a commit" in code_mismatch(dict(commit="", path="/a/celeris"), dict(commit="", path="/b/celeris"))
    assert code_mismatch(None, dict(commit="x", path="/b")) == ""          # a job submitted before cluster_code


def test_code_mismatch_reads_one_installation_through_a_link_as_the_same(tmp_path):
    """A copy without a commit (zip / wheel install) is compared by its folder. On a cluster where one file system is
    reached through a link (/scratch/x -> /gpfs/.../scratch), the dashboard and the node named the same installation
    by two paths, normpath read them as other code, and Live stages on the lane were refused. The same folder through
    a link is the same code; two different folders still are not."""
    from celeris.cluster import code_mismatch
    real = tmp_path / "gpfs" / "scratch" / "celeris"
    real.mkdir(parents=True)
    (tmp_path / "scratch").symlink_to(tmp_path / "gpfs" / "scratch")
    link = tmp_path / "scratch" / "celeris"
    assert code_mismatch(dict(commit="", path=str(link)), dict(commit="", path=str(real))) == ""
    assert code_mismatch(dict(commit="", path=str(real) + "/"), dict(commit="", path=str(link))) == ""
    other = tmp_path / "other" / "celeris"
    other.mkdir(parents=True)
    assert "copy without a commit" in code_mismatch(dict(commit="", path=str(link)), dict(commit="", path=str(other)))
    assert "copy without a commit" in code_mismatch(dict(commit="", path=str(link)),
                                                    dict(commit="", path=str(tmp_path / "gone" / "celeris")))


# ------------------------------------------------------------------------------- submissions while an input grows
def _submissions() -> int:
    """sbatch calls so far: the fake scheduler's job records (one per submitted script)."""
    import re
    d = os.environ["FAKE_SCHED_DIR"]
    return sum(bool(re.fullmatch(r"\d+\.json", n)) for n in os.listdir(d)) if os.path.isdir(d) else 0


def _node_did(p, j, rng):
    """What a node's run of a movie job leaves once it has been taken in (cluster.ingest final): its rows for every
    movie it had not done, status finished."""
    j = p.job(j.id)
    for m in (int(x) for x in p.movies()["id"]):
        if p.done(j, m):
            continue
        if j.type == "MotionCtf":
            path = j.per_movie("Micrographs", p.movie(m), ".mrc")
            p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
            p.add_micrograph(j, m, path, 1.0, (64, 64))
        elif j.type == "Pick":
            p.add_picks(j, m, dict(xy_a=rng.uniform(100, 4000, (20, 2)), score=rng.uniform(0, 1, 20)),
                        np.ones(20, bool), 0.1)
        else:
            p.add_particles(j, m, rng.uniform(100, 4000, (20, 2)), rng.standard_normal((20, 8, 8)).astype(np.float32),
                            4.0)
    if j.params.get("run_device") == "cluster":
        p.update_params(j, cluster_state="ended", cluster_where="")
    p.set_status(j, "finished", dict(p.summary_of(j), micrographs=len(p.movies())))


def _live_movie_chain_on_a_lane(tmp_path, **lane):
    """A Live session whose movie stages (MotionCtf -> Pick -> Extract) are jobs on a cluster lane, 3 movies done. The
    lane's node runs nothing (python "true"): the test takes the node's part (_node_did)."""
    from celeris import livesession as L
    from celeris.moviejobs import ImportSettings, import_job
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(3):
        (folder / f"m{i:03d}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(python="true", **dict(dict(live_long=False), **lane)))   # (batches; one long job fed by the
    imp = import_job(p, ImportSettings(movies=str(folder)))                     # inbox: test_live_cluster.py)
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"),
                             lane="fake")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), lane="fake")
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0), lane="fake")
    for j in (mc, pk, ex):
        _node_did(p, j, rng)
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L._sizes.clear()
    L._folder.clear()
    return p, imp, folder, rng


def _collect(p, imp, folder, rng, rounds, over=False):
    """rounds of a collection: a new movie (as a DownloadEMPIAR / the microscope writes them, taken in by the import
    stage), the Live tick, the dashboard's queue pass for cluster lanes (submit_ready), and the node's part for what
    was submitted. over: no new movie, the collection is over."""
    from celeris import livesession as L
    for _ in range(rounds):
        if not over:
            n = len(p.movies())
            (folder / f"m{n:03d}.tif").write_bytes(rng.bytes(2048))
            p.import_movies([str(folder / f"m{n:03d}.tif")], job=imp, live=True)
        L.tick(p, log=lambda *a: None)
        cluster.submit_ready(p, log=lambda *a: None)
        for r in p.jobs().itertuples():
            j = p.job(int(r.id))
            if j.status == "running" and j.params.get("run_device") == "cluster":
                _node_did(p, j, rng)


def test_a_live_movie_chain_on_a_lane_is_not_submitted_per_new_movie(tmp_path, monkeypatch):
    """EMPIAR-13411 on the cluster: MotionCtf -> Pick -> Extract (follow) on an LSF lane with
    movie_parts 4 as a Live session's movie stages, a DownloadEMPIAR adding a movie every ~20 s: the tick queued the
    chain again as soon as its last round had ended and one movie was new, so it was submitted about once a minute
    (108 submissions in a day). On a cluster lane the stage waits for live_batch new movies or live_every_s since
    its last submission, and does the rest once the collection is over."""
    from celeris import livesession as L
    p, imp, folder, rng = _live_movie_chain_on_a_lane(tmp_path, movie_parts=4, live_batch=10, live_every_s=3600)
    _collect(p, imp, folder, rng, 40)                      # 40 movies, one at a time
    n = _submissions()
    assert n == 4, n                                       # the first round, then one per 10 new movies (not 40)
    mc = p.job(int(L.load(p)["stages"]["motion"]["job"]))
    assert "10 new" in str(L.load(p)["stages"]["motion"].get("why")) and mc.status == "finished"
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    _collect(p, imp, folder, rng, 5, over=True)            # the collection is over: the rest in one more submission
    assert _submissions() == n + 1
    assert all(p.done(p.job(mc.id), int(m)) for m in p.movies()["id"])  # every movie done


def test_the_lanes_daily_limit_of_submissions(tmp_path, monkeypatch):
    """max_submits_day: a project submits at most that many scripts to a lane in any 24 hours (counted in the
    catalog: cluster.submitted); at the limit a ready job waits in the queue and its card says until when, and goes
    once the window has room again. A movie chain's parts take only the room left."""
    from celeris import livesession as L
    p, imp, folder, rng = _live_movie_chain_on_a_lane(tmp_path, max_submits_day=2, live_batch=1, live_every_s=3600)
    _collect(p, imp, folder, rng, 6)
    assert _submissions() == 2 and cluster.submissions(p, "fake")[0] == 2
    mc = p.job(int(L.load(p)["stages"]["motion"]["job"]))
    assert mc.status == "queued" and p.summary_of(mc)["gpu_wait"].startswith(cluster.CAP_WAIT), p.summary_of(mc)
    assert cluster.submit(p, mc, log=lambda *a: None) == [] and _submissions() == 2      # (api's _drive too)
    row = {r["stage"]: r for r in L.status(p)["stages"]}["motion"]
    assert row["why"].startswith(cluster.CAP_WAIT), row                                   # the Live card says so
    monkeypatch.setattr(cluster, "DAY_S", 0.5)                      # a day later
    time.sleep(0.6)
    _collect(p, imp, folder, rng, 1)
    assert _submissions() == 3 and "gpu_wait" not in p.summary_of(p.job(mc.id))
    monkeypatch.setattr(cluster, "DAY_S", 86400.0)
    monkeypatch.setattr(cluster, "MIN_PART", 1)
    lanes.save(p, _lane(python="true", max_submits_day=5, movie_parts=4, live_long=False))
    for j in ("motion", "pick", "extract"):                          # 3 left for today: parts within them
        p.set_status(p.job(int(L.load(p)["stages"][j]["job"])), "queued")
    p.forget(p.job(mc.id), [int(m) for m in p.movies()["id"]][:8])  # 8 movies to do again
    cluster.submit_ready(p, log=lambda *a: None)
    assert _submissions() == 5 and len(p.job(mc.id).params.get("cluster_ids") or [1]) == 2


def test_a_job_on_a_lane_with_a_growing_input_is_submitted_once(tmp_path):
    """The ordinary queue: a MotionCtf on a lane whose Import keeps taking in movies (Continue with new movies, as a
    DownloadEMPIAR fills its folder), a Pick of this machine set to follow it: one submission, whatever the polls."""
    from celeris.moviejobs import ImportSettings, import_job, import_more
    rng = np.random.default_rng(1)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(3):
        (folder / f"m{i:03d}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    lanes.save(p, _lane(python="true", movie_parts=4))
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"),
                             lane="fake")
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"),
                             params=dict(follow=True))
    for k in range(3, 9):
        f = folder / f"m{k:03d}.tif"
        f.write_bytes(rng.bytes(2048))
        os.utime(f, (time.time() - 120, time.time() - 120))          # (complete: not being written)
        import_more(p, imp, log=lambda *a: None)
        cluster.submit_ready(p, log=lambda *a: None)
        cluster.poll(p, force=True, log=lambda *a: None)
        time.sleep(0.5)
    assert len(p.movies()) == 9 and _submissions() == 1 and p.job(pk.id).status in ("queued", "failed")
