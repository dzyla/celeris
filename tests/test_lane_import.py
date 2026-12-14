# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Import and export of cluster lanes (lanes.import_plan / export_text, Project > Compute & storage's Import… and
Export): a lanes.yaml with several lanes, a name clash (rename or replace), an invalid lane refused with the reason
save() gives, a lane from another of the user's projects, secrets pointed out, the carried fields kept, and the
dashboard endpoints (an imported lane with commands of its own is saved only once they were marked as read). CPU,
no scheduler run, a few seconds.

    pytest -q tests/test_lane_import.py
"""
import os

import pytest
import yaml

from celeris import lanes, userprojects
from celeris.project import Project


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("CELERIS_LANES", str(cfg / "lanes.yaml"))
    monkeypatch.setenv("CELERIS_PROJECTS", str(cfg / "projects.json"))


SEVERAL = """
lanes:
- name: gpu-a
  kind: slurm
  queue: gpu
  gpus: 2
  path_map:
  - [/data/projects, /cluster/projects]
  avoid_hosts:
  - {host: node7, why: stuck}
  shell: ssh -T login bash --norc --noprofile -s
  chain: 4
- name: lsf-b
  kind: lsf
  queue: normal
- name: bad lane
  kind: slurm
- name: broken
  kind: torque
  time: soon
"""


def test_several_lanes_and_reasons(tmp_path):
    prj = Project(str(tmp_path / "p"))
    plan = lanes.import_plan(prj, lanes.parse_lanes_text(SEVERAL))
    by = {x["index"]: x for x in plan["lanes"]}
    assert plan["n_ok"] == 2 and len(plan["lanes"]) == 4
    a = by[0]
    assert a["ok"] and a["name"] == "gpu-a" and a["clash"] is None and a["suggest"] == "gpu-a"
    assert a["lane"]["path_map"] == [["/data/projects", "/cluster/projects"]]
    assert a["lane"]["avoid_hosts"][0]["host"] == "node7" and a["lane"]["chain"] == 4
    assert a["lane"]["shell"].startswith("ssh -T") and set(a["kept"]) == {"path_map", "avoid_hosts", "shell", "chain"}
    assert "shell" in a["commands"]                     # a login shell runs: shown in the editor, read before Save
    assert "gpu_survey" not in a["lane"]
    # refused with the reason save() would give, nothing else
    for i, want in ((2, "name:"), (3, "kind:")):
        assert not by[i]["ok"] and want in by[i]["error"], by[i]
        with pytest.raises(lanes.LaneError) as e:
            lanes.save(prj, {k: v for k, v in yaml.safe_load(SEVERAL)["lanes"][i].items()})
        assert str(e.value) == by[i]["error"]
    assert "time limit" in by[3]["error"]
    assert lanes.load(prj) == {}                        # the plan saved nothing


def test_one_lane_or_a_list_and_bad_text(tmp_path):
    prj = Project(str(tmp_path / "p"))
    assert len(lanes.parse_lanes_text("name: x\nkind: slurm\n")) == 1
    assert len(lanes.parse_lanes_text("- name: x\n  kind: slurm\n- name: y\n  kind: lsf\n")) == 2
    for bad, why in (("", "nothing"), ("lanes: [\n", "not YAML"), ("local: {scratch: /tmp}\n", "no lane"),
                     ("x" * (lanes.IMPORT_MAX + 1), "larger")):
        with pytest.raises(lanes.LaneError) as e:
            lanes.parse_lanes_text(bad)
        assert why in str(e.value)
    plan = lanes.import_plan(prj, ["just text"])
    assert not plan["lanes"][0]["ok"] and "mapping" in plan["lanes"][0]["error"]


def test_name_clash_rename_or_replace(tmp_path):
    prj = Project(str(tmp_path / "p"))
    lanes.save(prj, dict(name="gpu-a", kind="slurm", queue="gpu", gpus=2))
    lanes.save(prj, dict(name="gpu-a-2", kind="slurm", queue="other"))
    text = lanes.export_text([lanes.load(prj)["gpu-a"]])
    same = lanes.import_plan(prj, lanes.parse_lanes_text(text))["lanes"][0]
    assert same["clash"] == dict(name="gpu-a", scope="user") and same["same"]
    other = lanes.import_plan(prj, lanes.parse_lanes_text(
        "- {name: gpu-a, kind: slurm, queue: big}\n- {name: gpu-a, kind: lsf, queue: q}\n"))["lanes"]
    assert other[0]["clash"]["name"] == "gpu-a" and not other[0]["same"]
    assert other[0]["suggest"] not in ("gpu-a", "gpu-a-2") and other[0]["suggest"].startswith("gpu-a-")
    assert other[1]["suggest"] not in ("gpu-a", "gpu-a-2", other[0]["suggest"])     # given twice: a name of its own
    assert any("twice" in w for w in other[1]["warnings"])
    # rename: saved under the free name, the old one untouched; replace: the old one changed in place
    lanes.save(prj, dict(other[0]["lane"], name=other[0]["suggest"]))
    ls = lanes.load(prj)
    assert ls["gpu-a"]["queue"] == "gpu" and ls[other[0]["suggest"]]["queue"] == "big"
    lanes.save(prj, dict(other[0]["lane"]), old_name="gpu-a")
    assert lanes.load(prj)["gpu-a"]["queue"] == "big"


def test_export_round_trip_keeps_carried_fields(tmp_path, monkeypatch):
    prj = Project(str(tmp_path / "p"))
    lanes.save(prj, dict(name="c1", kind="lsf", queue="normal", path_map=[["/a", "/b"]], chain=3,
                         shell="ssh -T login bash -s", avoid_hosts=[dict(host="n1", why="stuck")],
                         gpu_survey=dict(scheduler=dict(time=1, nodes=[]))))
    text = lanes.export_text(list(lanes.load(prj).values()))
    d = yaml.safe_load(text)["lanes"][0]
    assert d["path_map"] == [["/a", "/b"]] and d["chain"] == 3 and d["shell"] and d["avoid_hosts"][0]["host"] == "n1"
    assert "gpu_survey" not in d and "scope" not in d
    other = Project(str(tmp_path / "q"))
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "cfg" / "lanes2.yaml"))   # another account's empty lanes.yaml
    it = lanes.import_plan(other, lanes.parse_lanes_text(text))["lanes"][0]
    assert it["ok"] and it["clash"] is None and it["lane"]["avoid_hosts"][0]["host"] == "n1"
    saved = lanes.save(other, it["lane"])
    assert saved["path_map"] == [["/a", "/b"]] and saved["chain"] == 3 and saved["avoid_hosts"][0]["host"] == "n1"


def test_secrets_are_pointed_out(tmp_path):
    prj = Project(str(tmp_path / "p"))
    plan = lanes.import_plan(prj, lanes.parse_lanes_text(
        "- name: s1\n  kind: slurm\n  setup: export API_TOKEN=abc123\n  password: hunter2\n"
        "- name: s2\n  kind: slurm\n  submit: sshpass -p xyz ssh login sbatch {script}\n"
        "- name: s3\n  kind: slurm\n  setup: export CELERIS_SCRATCH=$TMPDIR\n"))["lanes"]
    w1 = " ".join(plan[0]["warnings"])
    assert "setup" in w1 and "password: looks like a password" in w1 and "password" in plan[0]["ignored"]
    assert "password" not in (plan[0]["lane"] or {})
    assert any("submit" in w for w in plan[1]["warnings"])
    assert plan[2]["warnings"] == []                    # an environment variable is not a secret


def test_lane_from_another_project(tmp_path):
    mine = Project(str(tmp_path / "mine"))
    theirs = Project(str(tmp_path / "theirs"))
    lanes.save(theirs, dict(name="proj-lane", kind="slurm", queue="gpu", setup="module load cuda"), scope="project")
    assert lanes.import_sources(mine) == []                     # not on the user's list yet
    with pytest.raises(lanes.LaneError):
        lanes.project_lanes(mine, theirs.root)
    userprojects.add(theirs.root)
    userprojects.add(mine.root)
    src = lanes.import_sources(mine)
    assert [s["lanes"] for s in src] == [["proj-lane"]] and os.path.samefile(src[0]["root"], theirs.root)
    plan = lanes.import_plan(mine, lanes.project_lanes(mine, theirs.root), source="project", source_root=theirs.root)
    it = plan["lanes"][0]
    assert it["ok"] and it["name"] == "proj-lane" and it["commands"] == {"setup": "module load cuda"}
    assert any("never approved" in w for w in it["warnings"])  # (approved nowhere: this account never saw them)
    with pytest.raises(lanes.LaneError):                        # a folder not on the list is never read
        lanes.project_lanes(mine, str(tmp_path))


def test_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    lanes.save(prj, dict(name="gpu-a", kind="slurm", queue="gpu"))
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/api/project/lanes/export", params={"name": "gpu-a"})
    assert r.status_code == 200 and yaml.safe_load(r.json()["yaml"])["lanes"][0]["queue"] == "gpu"
    assert c.get("/api/project/lanes/export", params={"name": "nope"}).status_code == 400
    plan = c.post("/api/project/lanes/import", json={"text": SEVERAL}).json()
    assert plan["n_ok"] == 2 and not plan["lanes"][2]["ok"]
    assert c.post("/api/project/lanes/import", json={"text": "a: [\n"}).status_code == 400
    assert c.post("/api/project/lanes/import", json={"project": str(tmp_path)}).status_code == 400
    assert c.get("/api/project/lanes/sources").json() == {"projects": []}
    lane = plan["lanes"][0]["lane"]                          # carries a login shell: a command
    r = c.post("/api/project/lanes", json={"lane": lane, "scope": "user", "imported": True})
    assert r.status_code == 400 and "read them" in r.json()["detail"]
    r = c.post("/api/project/lanes/test", json={"lane": lane, "imported": True, "commands_read": False})
    assert r.status_code == 400
    r = c.post("/api/project/lanes", json={"lane": lane, "scope": "user", "imported": True, "commands_read": True})
    assert r.status_code == 200, r.text
    got = lanes.load(prj)["gpu-a"]                           # (replaced: the same name)
    assert got["avoid_hosts"][0]["host"] == "node7" and got["chain"] == 4 and got["path_map"]
    plain = plan["lanes"][1]["lane"]                         # no commands of its own: saved as a typed one
    assert c.post("/api/project/lanes", json={"lane": plain, "scope": "user", "imported": True}).status_code == 200
