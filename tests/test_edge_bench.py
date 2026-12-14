# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/edge_bench.py (the small-device benchmark): packing the data folder, the emulation command, a failed stage's
row, the record's public form and the report table. The jobs themselves are not run here (hours on a CPU).

    CELERIS_DEVICE=cpu pytest -q tests/test_edge_bench.py
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import edge_bench as eb  # noqa: E402

STAR = """
data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnImagePixelSize #3
_rlnImageSize #4
opticsGroup1 1 1.2445 256

data_particles

loop_
_rlnImageName #1
_rlnOpticsGroup #2
000001@data/003/Particles/m1.mrcs 1
000002@data/003/Particles/m1.mrcs 1
000001@data/003/Particles/m2.mrcs 1
"""


def test_pack_keeps_relative_stack_paths(tmp_path):
    src = tmp_path / "prj"
    (src / "data" / "003" / "Particles").mkdir(parents=True)
    for m in ("m1", "m2"):
        (src / "data" / "003" / "Particles" / f"{m}.mrcs").write_bytes(b"x" * 16)
    star = tmp_path / "p.star"
    star.write_text(STAR, encoding="utf-8")
    (tmp_path / "model.cif").write_text("data_x\n", encoding="utf-8")
    movies = tmp_path / "mov"
    movies.mkdir()
    for i in range(6):
        (movies / f"a{i}.tiff").write_bytes(b"t")
    (tmp_path / "gain.mrc").write_bytes(b"g")
    dest = tmp_path / "edge"
    eb.main(["pack", "--star", str(star), "--project-dir", str(src), "--model", str(tmp_path / "model.cif"),
             "--movies", str(movies / "*.tiff"), "--gain", str(tmp_path / "gain.mrc"), "--n-movies", "4",
             "--dest", str(dest)])
    assert (dest / "particles" / "data" / "003" / "Particles" / "m2.mrcs").exists()
    assert (dest / "particles" / "particles.star").read_text(encoding="utf-8") == STAR
    assert sorted(os.listdir(dest / "movies")) == ["a0.tiff", "a1.tiff", "a2.tiff", "a3.tiff"]
    assert (dest / "gain.mrc").exists()
    cfg = json.loads((dest / "bench.json").read_text(encoding="utf-8"))
    assert (cfg["particles"], cfg["stacks"], cfg["sym"], cfg["k2d"]) == (3, 2, "D2", 25)


def test_pack_refuses_stacks_outside_the_project(tmp_path):
    star = tmp_path / "p.star"
    star.write_text(STAR.replace("data/003/Particles/m2.mrcs", "../elsewhere/m2.mrcs"), encoding="utf-8")
    with pytest.raises(SystemExit):
        eb.main(["pack", "--star", str(star), "--project-dir", str(tmp_path), "--dest", str(tmp_path / "d")])


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="the emulation uses Linux CPU affinity")
def test_emulation_command(monkeypatch):
    monkeypatch.setattr(eb.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(eb.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4, 5, 6, 7, 8})
    monkeypatch.setattr(eb.sys, "argv", ["edge_bench.py", "run", "--emulate", "pi5-8g", "--data", "D", "--root", "R",
                                         "--out", "o.json"])
    a = SimpleNamespace(emulate="pi5-8g", cpus="")
    monkeypatch.delenv("CELERIS_EDGE_PROFILE", raising=False)
    argv = eb._emulated(a)
    assert argv[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert "MemoryMax=8G" in argv and "MemorySwapMax=0" in argv and "OOMPolicy=continue" in argv
    assert "CPUQuota=400%" in argv
    assert "CELERIS_DEVICE=cpu" in argv and "OMP_NUM_THREADS=4" in argv
    assert argv[argv.index("taskset") + 2] == "0,1,2,3"
    assert "--emulate" not in argv and argv[-6:] == ["--data", "D", "--root", "R", "--out", "o.json"]
    a = SimpleNamespace(emulate="orin-nano-shared", cpus="8-13")
    argv = eb._emulated(a)
    assert "CELERIS_VRAM_GB=3" in argv and "MemoryMax=4G" in argv and "CELERIS_DEVICE=cpu" not in argv
    assert argv[argv.index("taskset") + 2] == "8-13"


def test_failed_stage_is_recorded(tmp_path):
    """A stage whose process ends without a result (here: an unknown stage) is a failed row with its exit code."""
    a = SimpleNamespace(data=str(tmp_path), root=str(tmp_path), gpus="", verbose=False, settings="")
    (tmp_path / "bench.json").write_text(json.dumps(eb.BENCH), encoding="utf-8")
    row = eb._child(a, "nonsense", str(tmp_path / "r.json"))
    assert row["status"] == "failed" and row["exit_code"] != 0 and "exit code" in row["error"]
    assert row["wall_s"] > 0 and (os.name == "nt" or row["peak_rss_gb"] > 0.05)            # (it imported celeris before it failed)


def test_report_table_and_public_arguments():
    rec = dict(case="edge_x", profile="pi5-8g", stages=[
        dict(stage="class2d", status="finished", wall_s=10.0, peak_rss_gb=2.2),
        dict(stage="refine3d", status="finished", wall_s=40.0, peak_rss_gb=3.8, peak_gpu_reserved_gb=5.8,
             summary=dict(resolution_a=3.06)),
        dict(stage="score", status="finished", wall_s=20.0, scores={"mm_fsc05_a": 3.02, "mm_5_4": 0.91}),
        dict(stage="initialmodel", status="failed", wall_s=5.0, error="killed by SIGKILL (out of memory)")])
    t = eb.table([rec])
    assert "| edge_x | pi5-8g | refine3d | finished | 40.0 | 3.8 | 5.8 | 3.06 A |" in t
    assert "map-model FSC 0.5 3.02 A" in t and "killed by SIGKILL" in t
    args = eb.public_arguments(dict(data="/home/x/edge", root="/scratch/run", out="/tmp/o.json", stages="class2d"),
                               "edge_x")
    assert args == dict(case="edge_x", data="<private>", root="<private>", stages="class2d")


def test_report_json_merges_records_and_refuses_paths(tmp_path, capsys):
    ok = dict(case="edge_a", profile="pi5-8g", arguments=dict(data="<private>"),
              stages=[dict(stage="class2d", status="finished", wall_s=1.0)])
    bad = dict(case="edge_b", profile="pi5-8g",
               stages=[dict(stage="motion", status="failed", error="no such file /home/someone/movies/a.tiff")])
    (tmp_path / "a.json").write_text(json.dumps(ok), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(bad), encoding="utf-8")
    out = tmp_path / "all.json"
    eb.main(["report", str(tmp_path / "a.json"), "--json", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["records"] == [ok]
    with pytest.raises(SystemExit):
        eb.main(["report", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--json", str(tmp_path / "x.json")])
    assert not (tmp_path / "x.json").exists()


def test_emulation_drops_only_its_own_arguments(monkeypatch):
    """--emulate PROFILE and --emulate=PROFILE go; a value that happens to be a profile's name (a case ID) stays; a run
    inside an emulated scope refuses to emulate again."""
    monkeypatch.setattr(eb.shutil, "which", lambda name: "/usr/bin/" + name)
    for args in (["--emulate", "pi5-8g"], ["--emulate=pi5-8g"]):
        monkeypatch.setattr(eb.sys, "argv", ["edge_bench.py", "run", *args, "--case", "pi5-8g", "--data", "D",
                                             "--root", "R", "--out", "o.json"])
        argv = eb._emulated(SimpleNamespace(emulate="pi5-8g", cpus="0-3"))
        tail = argv[argv.index(eb.os.path.abspath(eb.__file__)) + 1:]
        assert tail == ["run", "--case", "pi5-8g", "--data", "D", "--root", "R", "--out", "o.json"]
    monkeypatch.setenv("CELERIS_EDGE_PROFILE", "pi5-8g")
    with pytest.raises(SystemExit):
        eb.main(["run", "--emulate", "pi5-8g", "--data", "D", "--root", "R", "--out", "o.json"])


def test_a_stale_result_is_not_taken_for_a_new_run(tmp_path):
    (tmp_path / "bench.json").write_text(json.dumps(eb.BENCH), encoding="utf-8")
    stale = tmp_path / "r.json"
    stale.write_text(json.dumps(dict(stage="nonsense", status="finished", seconds=1.0)), encoding="utf-8")
    a = SimpleNamespace(data=str(tmp_path), root=str(tmp_path), gpus="", verbose=False, settings="")
    row = eb._child(a, "nonsense", str(stale))
    assert row["status"] == "failed"


def test_device_facts_come_from_a_child(tmp_path):
    facts = eb._facts_child(str(tmp_path))
    assert facts["machine"] and facts["cores_usable"] >= 1 and "torch" in facts
    assert os.name == "nt" or facts["parent_rss_mb"] > 0             # (the caller's own peak RSS: recorded beside the facts)


def test_cpu_model_from_lscpu_on_arm(tmp_path):
    """64-bit ARM without a model name in /proc/cpuinfo (a GB10): the core names from lscpu, not "aarch64"."""
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd87\n", encoding="utf-8")
    lscpu = lambda cmd, t: (0, "Model name:   Cortex-X925\nModel name:   Cortex-A725\n")   # noqa: E731
    assert eb._cpu_model(str(info), lscpu) == "Cortex-X925 + Cortex-A725"
    info.write_text("model name\t: AMD Ryzen Threadripper PRO 9955WX 16-Cores\n", encoding="utf-8")
    assert eb._cpu_model(str(info), lscpu) == "AMD Ryzen Threadripper PRO 9955WX 16-Cores"
    info.write_text("processor\t: 0\n", encoding="utf-8")
    assert eb._cpu_model(str(info), lambda cmd, t: (127, "")) not in ("", None)
