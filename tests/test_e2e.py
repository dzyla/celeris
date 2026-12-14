# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The End to end page's numbers (celeris/e2e.py), from catalog rows and summaries alone; no GPU.

    pytest -q tests/test_e2e.py
"""
import os

from celeris import e2e


def _job(i, typ, inputs=(), status="finished", **k):
    return dict(id=i, name=f"{i:03d}_{typ.lower()}", type=typ, label="", status=status, inputs=list(inputs), params=k.pop("params", {}), **k)


def _chain():
    rows = [_job(1, "Import"), _job(2, "MotionCtf", [1]), _job(3, "Pick", [2]), _job(4, "Extract", [3]), _job(5, "Class2D", [4]),
            _job(6, "Select", [5]), _job(7, "InitialModel", [6]), _job(8, "Refine3D", [4, 7]), _job(9, "Sharpen", [8])]
    summ = {1: dict(movies=24), 2: dict(micrographs=24, ctf_fit_res_a=dict(median=3.3), seconds=100.0),
            3: dict(picks=5000, picks_per_micrograph=208.3, seconds=100.2), 4: dict(particles=4900, box=256, apix=1.2, seconds=100.3),
            5: dict(particles=4900, classes=50, max_res_a=6.0, seconds=60.0), 6: dict(particles=3500, rejected=1400),
            7: dict(particles=3500, resolution_a=11.0, sym="D2", seconds_total=40.0), 8: dict(particles_used=3400, resolution_a=3.3, sym="D2", seconds=200.0),
            9: dict(resolution_a=3.2, b_factor=-60.0, seconds=2.0)}
    return rows, summ


def test_route_counts_times_quality():
    rows, summ = _chain()
    d = e2e.overview(rows, summ)
    assert [j["type"] for j in d["route"]] == ["Import", "MotionCtf", "Pick", "Extract", "Class2D", "Select", "InitialModel", "Refine3D", "Sharpen"]
    by = {j["type"]: j for j in d["route"]}
    assert by["Extract"]["came"] == 5000 and by["Extract"]["out"] == 4900 and by["Extract"]["kept"] == 98.0
    assert by["Select"]["came"] == 4900 and by["Select"]["out"] == 3500 and round(by["Select"]["kept"]) == 71
    assert by["Pick"]["kept"] is None                               # picks are not a share of micrographs
    assert by["Pick"]["came"] == 24 and by["Pick"]["came_unit"] == "micrographs"
    assert by["MotionCtf"]["quality"]["v"] == 3.3 and by["Refine3D"]["quality"]["u"] == "Å"
    assert d["map"]["n"] == "009" and d["map"]["v"] == 3.2
    assert [f["unit"] for f in d["funnel"]][:4] == ["movies", "micrographs", "picks", "particles"]
    assert d["state"] == "finished" and d["totals"]["lost"] == 0


def test_long_runs_and_subsets_in_the_numbers():
    rows, summ = _chain()
    rows[3:3] = [_job(20, "Curate", [2])]                           # it judged a subset: its own numbers, not its input's
    rows[4]["inputs"] = [3]
    summ[20] = dict(accepted=87, rejected=13)
    cur = e2e.overview(rows, summ, target=20)["route"][-1]
    assert cur["came"] == 100 and cur["out"] == 87 and cur["kept"] == 87.0
    fun = e2e._short([dict(n=str(i), unit="particles", out=100 - i, type="Refine3D") for i in range(6)])
    assert [f["n"] for f in fun] == ["0", "5"] and fun[1]["skipped"] == 4
    assert e2e.quality("HeteroRefine", dict(classes=3, best_resolution_a=10.07)) == dict(v=10.07, u="Å", c="best of 3 classes")


def test_movie_chain_time_counted_once():
    rows, summ = _chain()
    d = e2e.overview(rows, summ)
    by = {j["type"]: j for j in d["route"]}
    assert by["Pick"].get("with") == "002" and by["Extract"].get("with") == "002" and "with" not in by["MotionCtf"]
    assert d["totals"]["route_s"] == 100.0 + 60 + 40 + 200 + 2
    assert abs(sum(j["share"] or 0 for j in d["route"]) - 100) < 1
    assert by["Pick"]["share"] is None


def test_movie_chain_time_by_its_process_not_by_rounded_seconds():
    """The tutorial's beta-galactosidase chain reported 98.8 / 99.4 / 99.8 s for MotionCtf / Pick / Extract (one
    process): rounded into 2 s buckets, Pick fell into another bucket than MotionCtf and the chain's time was counted
    twice. And two movie jobs run apart that took the same time are two times, not one."""
    rows, summ = _chain()
    summ[2]["seconds"], summ[3]["seconds"], summ[4]["seconds"] = 98.8, 99.4, 99.8
    d = e2e.overview(rows, summ)                                    # (no process record: times within 2 s of the first)
    by = {j["type"]: j for j in d["route"]}
    assert by["Pick"].get("with") == "002" and by["Extract"].get("with") == "002"
    assert d["totals"]["route_s"] == 98.8 + 60 + 40 + 200 + 2
    for i, t0 in ((1, 1000.00), (2, 1000.08), (3, 1000.13)):       # the scheduler's record: one process
        rows[i]["params"] = dict(run_pid=4242, run_host="node1", run_started=t0)
    summ[2]["seconds"], summ[3]["seconds"], summ[4]["seconds"] = 95.0, 99.4, 104.0   # (far apart, the same process)
    by = {j["type"]: j for j in e2e.overview(rows, summ)["route"]}
    assert by["Pick"].get("with") == "002" and by["Extract"].get("with") == "002" and "with" not in by["MotionCtf"]
    rows[2]["params"] = dict(run_pid=5151, run_host="node1", run_started=2000.0)     # Pick run later, alone, as long
    summ[2]["seconds"], summ[3]["seconds"], summ[4]["seconds"] = 100.0, 100.0, 30.0
    rows[3]["params"] = dict(run_pid=6161, run_host="node1", run_started=3000.0)
    d = e2e.overview(rows, summ)
    by = {j["type"]: j for j in d["route"]}
    assert "with" not in by["Pick"] and "with" not in by["Extract"]
    assert d["totals"]["route_s"] == 100.0 + 100.0 + 30.0 + 60 + 40 + 200 + 2


def test_ctfrefine_counts_what_it_passes_on_and_no_share_above_100():
    """CtfRefine counts what it passes on (its table): on a whole refinement every image of the selection, the
    refinement's left-out duplicates too - more than the refinement used, so no share kept (the route read "in 3,679,
    out 3,685, kept 100.2 %" on the tutorial's beta-galactosidase run). It refined 3,679."""
    rows, summ = _chain()
    rows += [_job(10, "CtfRefine", [8, 6]), _job(11, "Refine3D", [10, 8]), _job(12, "SymExpand", [11])]
    summ[8] = dict(particles=3679, particles_used=3679, resolution_a=3.1, sym="D2", seconds=170.0)
    summ.update({10: dict(particles=3685, refined=3679, seconds=60.0), 11: dict(particles=3664, particles_used=3664, resolution_a=3.0, seconds=160.0),
                 12: dict(particles=14656)})
    by = {j["n"]: j for j in e2e.overview(rows, summ, target=12)["route"]}
    assert by["010"]["came"] == 3679 and by["010"]["out"] == 3685 and by["010"]["kept"] is None
    assert by["011"]["came"] == 3685 and by["011"]["out"] == 3664 and by["011"]["kept"] == 99.4
    assert by["012"]["out"] == 14656 and by["012"]["kept"] is None       # four copies of each: not a share kept
    assert all(j["kept"] is None or j["kept"] <= 100 for j in by.values())


def test_imported_stack_counts_the_import_job_once():
    """An imported particle stack: ImportParticles made the Import / MotionCtf / Extract records in its own process; the
    route counts its whole time on the first record (not the record's own part of it)."""
    rows = [_job(9, "ImportParticles"), _job(10, "Import", params=dict(made_by=9)), _job(11, "MotionCtf", [10], params=dict(made_by=9)),
            _job(12, "Extract", [11], params=dict(made_by=9)), _job(13, "Class2D", [12])]
    summ = {9: dict(seconds=11.7), 10: dict(seconds=1.6), 11: {}, 12: dict(seconds=9.2, particles=1000), 13: dict(seconds=60.0)}
    d = e2e.overview(rows, summ, target=13)
    by = {j["type"]: j for j in d["route"]}
    assert "ImportParticles" not in by
    assert by["Import"]["seconds"] == 11.7 and by["Import"]["made_by"] == "009"
    assert by["MotionCtf"]["with"] == "010" and by["Extract"]["with"] == "010"
    assert d["totals"]["route_s"] == 11.7 + 60


def test_stage_that_lost_everything():
    rows, summ = _chain()
    summ[4] = dict(particles=0, box=256, apix=1.2, seconds=1.0)
    d = e2e.overview(rows, summ)
    x = next(j for j in d["route"] if j["type"] == "Extract")
    assert x["lost"] and "Nothing came out" in x["warnings"][0] and d["totals"]["lost"] == 1


def test_failure_and_warnings_shown():
    rows, summ = _chain()
    rows[-2]["status"] = "failed"
    summ[8] = dict(error="CUDA out of memory", warnings=["a warning"])
    d = e2e.overview(rows, summ)
    r = next(j for j in d["route"] if j["type"] == "Refine3D")
    assert r["warnings"][0].startswith("Failed: CUDA") and "a warning" in r["warnings"] and d["state"] == "failed"


def test_branches_and_choosing_the_end():
    rows, summ = _chain()
    rows.append(_job(10, "Pick", [2]))                              # a second pick: its own line of work
    rows.append(_job(11, "Refine3D", [4, 8]))
    rows.append(_job(12, "Sharpen", [11]))
    summ.update({10: dict(picks=9000), 11: dict(particles_used=3400, resolution_a=3.1, seconds=100.0), 12: dict(resolution_a=3.0)})
    d = e2e.overview(rows, summ)
    assert d["target"] == 12 and d["map"]["v"] == 3.0
    assert {b["id"] for b in d["branches"]} == {9, 10}              # the earlier Sharpen and the second pick
    assert next(b for b in d["branches"] if b["id"] == 10)["from"] == "002"
    assert all(b["on_route"] for b in d["branches"])
    assert {e["id"] for e in d["ends"]} == {9, 10, 12}
    d2 = e2e.overview(rows, summ, target=9)
    assert d2["target"] == 9 and {b["id"] for b in d2["branches"]} == {10, 11, 12}
    # a job marked final wins
    d3 = e2e.overview(rows, summ, finals={9})
    assert d3["target"] == 9
    # a comparison made from the map is not the end of the chain; a failed newest job neither
    rows.append(_job(13, "VolumeTools", [12]))
    assert e2e.overview(rows, summ)["target"] == 12
    rows.append(_job(14, "Refine3D", [4, 8], status="failed"))
    assert e2e.overview(rows, summ)["target"] == 12
    # deleted jobs are gone
    rows[-1]["status"] = rows[-2]["status"] = rows[-3]["status"] = "deleted"
    assert e2e.overview(rows, summ)["target"] != 12


def test_running_queued_waiting_and_cluster():
    rows, summ = _chain()
    for r in rows[5:]:
        r["status"] = "queued"
    summ = {k: v for k, v in summ.items() if k <= 5}
    rows[5]["status"] = "waiting"
    d = e2e.overview(rows, summ)
    assert d["state"] == "waiting" and d["map"] is None
    rows[5]["status"] = "finished"
    rows[6].update(status="running", params=dict(run_started=1000.0), lane="slurm", cluster=dict(state="running", where="node1", note=""))
    d = e2e.overview(rows, summ, now=1090.0)
    r = next(j for j in d["route"] if j["type"] == "InitialModel")
    assert r["seconds"] == 90.0 and r["lane"] == "slurm" and r["cluster"]["where"] == "node1" and d["state"] == "running"


def test_empty_and_older_jobs_without_times():
    assert e2e.overview([], {})["route"] == []
    rows, summ = _chain()
    summ = {k: {a: b for a, b in v.items() if a != "seconds"} for k, v in summ.items()}
    rows[1]["params"] = dict(run_started=100.0, run_finished=160.0)
    d = e2e.overview(rows, summ)
    assert next(j for j in d["route"] if j["type"] == "MotionCtf")["seconds"] == 60.0
    assert next(j for j in d["route"] if j["type"] == "Extract")["seconds"] is None


def test_home_overview_follows_one_branch_and_structured_values():
    rows, summ = _chain()
    rows.extend([_job(10, "MotionCtf"), _job(11, "Extract", [10]), _job(12, "Class3D", [11]),
                 _job(13, "Select", [12])])
    summ.update({10: dict(micrographs=999), 11: dict(particles=9999),
                 12: dict(classes=3, particles=9999), 13: dict(particles=9000)})
    d = e2e.home_overview(rows, summ, target=9)
    cards = {c["title"]: c for c in d["stages"]}
    assert cards["Micrographs"]["value"] == 24
    assert cards["Particles"]["value"] == 3400 and cards["Particles"]["job"] == "008_refine3d"     # behind the map
    assert cards["2D classes"]["value"] == 3500
    assert cards["3D map"]["value"] == 3.2
    assert d["suggest"] == "009_sharpen" and "011_extract" not in d["jobs"]
    d2 = e2e.home_overview(rows, summ, target=13)
    assert next(c for c in d2["stages"] if c["key"] == "d2")["job"] is None
    assert next(c for c in d2["stages"] if c["key"] == "ptc")["value"] == 9999


def test_home_overview_models_final_target_and_missing_values():
    rows, summ = _chain()
    rows.extend([_job(10, "FitModel", [9]), _job(11, "RefineModel", [9, 10]), _job(12, "ModelValidate", [9, 11])])
    summ.update({10: dict(atoms=1000), 11: dict(atoms=1200), 12: dict(atoms=1200)})
    d = e2e.home_overview(rows, summ)
    assert d["target"] == 12 and d["model"] == "012_modelvalidate"
    assert next(c for c in d["stages"] if c["title"] == "Atomic model")["value"] == 1200
    assert d["map"] == "009_sharpen" and d["evidence"]["summary"]["resolution_a"] == 3.2
    summ[12]["resolution_a"] = 3.3
    assert e2e.overview(rows, summ)["map"]["type"] == "Sharpen"
    assert e2e.home_overview(rows, summ, finals={9})["target"] == 9
    summ[12] = dict(atoms=0)
    assert next(c for c in e2e.home_overview(rows, summ)["stages"] if c["title"] == "Atomic model")["value"] == 0
    summ[12] = {}
    assert next(c for c in e2e.home_overview(rows, summ)["stages"] if c["title"] == "Atomic model")["value"] == "Ready"
    assert e2e.home_overview([], {})["target"] is None


def test_automatic_target_follows_the_branch_that_got_furthest():
    """No job marked final: the branch with the deepest result (model > refined map > first 3D model > 2D > particles >
    micrographs), then the better map, then the newest - not a later re-run that stopped at a first 3D model."""
    rows, summ = _chain()
    rows.extend([_job(10, "FitModel", [9]), _job(11, "Class2D", [4]), _job(12, "Select", [11]),
                 _job(13, "InitialModel", [12])])
    summ.update({10: dict(atoms=1000), 11: dict(classes=40), 12: dict(particles=3000, rejected=1900),
                 13: dict(particles=3000, resolution_a=21.2)})
    d = e2e.home_overview(rows, summ)
    assert d["target"] == 10 and d["model"] == "010_fitmodel" and d["map"] == "009_sharpen"
    assert next(c for c in d["stages"] if c["key"] == "d3")["value"] == 3.2
    assert e2e.home_overview(rows, summ, finals={13})["target"] == 13          # a final result first
    assert e2e.overview(rows[:9] + rows[10:], summ)["target"] == 9             # refined map over the newer first model
    # same depth: the better map, then the newest
    rows2, summ2 = _chain()
    rows2.extend([_job(10, "Refine3D", [4, 7]), _job(11, "Refine3D", [4, 7])])
    summ2.update({10: dict(resolution_a=3.0), 11: dict(resolution_a=3.4)})
    assert e2e.overview(rows2, summ2)["target"] == 10
    summ2[11]["resolution_a"] = 3.0
    assert e2e.overview(rows2, summ2)["target"] == 11
    # models tie on the map they were made on
    summ2[11]["resolution_a"] = 3.4
    rows2.extend([_job(12, "FitModel", [10]), _job(13, "FitModel", [11])])
    assert e2e.overview(rows2, summ2)["target"] == 12
    # no map: 2D over newer particles
    rows3 = [_job(1, "Import"), _job(2, "MotionCtf", [1]), _job(3, "Pick", [2]), _job(4, "Extract", [3]),
             _job(5, "Class2D", [4]), _job(6, "Extract", [3])]
    assert e2e.overview(rows3, {})["target"] == 5
    assert [e2e.depth(t) for t in ("FitModel", "Sharpen", "InitialModel", "Select", "Polish", "MotionCtf", "MaskCreate")] \
        == [5, 4, 3, 2, 1, 0, -1]


def test_automatic_target_prefers_a_finished_map_to_a_queued_model():
    """A queued Structor on a 14 A first model does not displace an independent finished 3 A refinement; with nothing
    finished the queued job is the target."""
    rows, summ = _chain()
    rows.append(_job(10, "Structor", [7], status="queued"))
    assert e2e.overview(rows, summ)["target"] == 9
    rows2 = [_job(1, "Import"), _job(2, "MotionCtf", [1]), _job(3, "Refine3D", [2], status="running"),
             _job(4, "Structor", [3], status="queued")]
    assert e2e.overview(rows2, {})["target"] == 4


def test_automatic_target_ranks_a_model_by_the_class_it_was_made_on():
    """A model fitted to class 2 (10 A) of a Class3D is not ranked by its class 1 (3 A): the model on a 4 A refinement
    wins. A bare job reference reads the class with most particles, as the map loader does."""
    rows, summ = _chain()
    rows.extend([_job(10, "Class3D", [4]), _job(11, "FitModel", [10], params=dict(map="10:2")),
                 _job(12, "Refine3D", [4, 7]), _job(13, "FitModel", [12], params=dict(map="12"))])
    summ.update({10: dict(class_table=[dict(cls=1, particles=900, resolution_a=3.0),
                                       dict(cls=2, particles=100, resolution_a=10.0)]),
                 12: dict(resolution_a=4.0)})
    assert e2e.overview(rows, summ)["target"] == 13
    rows[-3]["params"] = dict(map="10")
    assert e2e.overview(rows, summ)["target"] == 11
    rows[-3]["params"] = dict(map="10", cls=2)
    assert e2e.overview(rows, summ)["target"] == 13


def test_home_overview_tomography_zero_and_unfinished_targets():
    rows = [_job(1, "TomoImport"), _job(2, "TomoExtract", [1]), _job(3, "TomoRefine3D", [2], status="queued")]
    summ = {1: dict(tilt_series=4), 2: dict(particles=0)}
    d = e2e.home_overview(rows, summ)
    assert d["target"] == 3 and d["suggest"] is None
    assert next(c for c in d["stages"] if c["title"] == "Tilt series")["value"] == 4
    assert next(c for c in d["stages"] if c["key"] == "ptc")["value"] == 0
    assert d["map"] is None


def test_large_project_is_quick():
    """The overview of a 3,000-job chain grows with the number of jobs, not its square, and costs about what a copy of
    its rows does: timed against itself on 300 jobs (linear: 10x; quadratic: 100x; measured 12 - 20x) and against
    copy.deepcopy of the rows (measured 1.8 - 2.9x), both in this process, the best of several interleaved runs. The
    times are this thread's CPU time, not wall-clock: an absolute limit (0.5 s, 18 ms unloaded) failed under load, and
    so did wall-clock ratios (300 jobs 1.3 ms, 2,999 jobs 66 ms: a short run fits in one time slice of a busy core, a
    long one is always cut). Each sample is several calls, ~20 ms or more (clocks of coarse resolution)."""
    import copy
    import time

    def chain(n):
        rows = [_job(1, "Import")] + [_job(i, "Refine3D", [i - 1]) for i in range(2, n + 1)]
        return rows, {r["id"]: dict(particles=1000, resolution_a=4.0, seconds=1.0) for r in rows}
    small, large = chain(300), chain(2999)
    d = e2e.overview(*large)
    assert len(d["route"]) == 2999 and len(d["ends"]) <= 40

    def took(k, f, *a):                               # CPU seconds per call, k calls
        t0 = time.thread_time()
        for _ in range(k):
            f(*a)
        return (time.thread_time() - t0) / k
    t_small = t_large = t_copy = float("inf")
    for _ in range(5):
        t_small = min(t_small, took(20, e2e.overview, *small))
        t_large = min(t_large, took(2, e2e.overview, *large))
        t_copy = min(t_copy, took(4, copy.deepcopy, large[0]))
    ms = f"300 jobs {1e3 * t_small:.1f} ms, 2,999 jobs {1e3 * t_large:.1f} ms, a copy of their rows {1e3 * t_copy:.1f} ms"
    assert t_large < 40 * t_small, ms
    assert t_large < 20 * t_copy, ms


def test_thumb_only_what_exists(tmp_path):
    root = str(tmp_path)
    assert e2e.thumb(root, "005_class2d", "Class2D") == ""
    assert not os.listdir(root)                                     # it makes nothing
    os.makedirs(tmp_path / "jobs" / "005_class2d")
    (tmp_path / "jobs" / "005_class2d" / "gallery.png").write_bytes(b"x")
    assert e2e.thumb(root, "005_class2d", "Class2D") == "jobs/005_class2d/gallery.png"
    snap = tmp_path / "data" / "008" / "snapshots"
    snap.mkdir(parents=True)
    (snap / "map_0_1_2.png").write_bytes(b"x")
    assert e2e.thumb(root, "008_refine3d", "Refine3D") == "data/008/snapshots/map_0_1_2.png"
    prev = tmp_path / "data" / "002" / "Preview"
    prev.mkdir(parents=True)
    (prev / "a.ps.png").write_bytes(b"x")
    (prev / "a.png").write_bytes(b"x")
    assert e2e.thumb(root, "002_motionctf", "MotionCtf") == "data/002/Preview/a.png"


def test_thumb_is_the_map_not_the_mask(tmp_path):
    """The snapshot cache holds every volume a user looked at; the picture is the map's, not the mask's
    ('mask_...' sorts after 'map_...')."""
    import json
    import time
    root = str(tmp_path)
    snap = tmp_path / "data" / "066" / "snapshots"
    snap.mkdir(parents=True)

    def put(stem, vol, t):
        (snap / f"{stem}.png").write_bytes(b"x")
        if vol:
            (snap / f"{stem}.json").write_text(json.dumps({"file": vol}))
        os.utime(snap / f"{stem}.png", (t, t))

    now = time.time()
    put("j066_map_masked_None_1_2_r3", "j066_map_masked.mrc", now - 50)
    put("j066_mask_None_1_2_r3", "j066_mask.mrc", now)              # newest and last by name
    put("j066_half2_unfil_None_1_2_r3", "j066_half2_unfil.mrc", now)
    put("j066_localres_None_1_2_r3", "", now)                        # no sidecar: judged by its name
    put("j066_local_b_None_1_2_r3", "j066_local_b.mrc", now)        # B factors, not density
    put("particles_v2_1700000000000", "", now)                       # Results' particle sheet, same folder
    got = e2e.thumb(root, "066_densitymodify", "DensityModify", main="j066_map_masked.mrc")
    assert got == "data/066/snapshots/j066_map_masked_None_1_2_r3.png"
    assert e2e.thumb(root, "066_densitymodify", "DensityModify") == got   # without main: still no mask / half map
    put("j066_map_None_1_2_r3", "j066_map.mrc", now)                 # an unmasked map, newer: the main one still wins
    assert e2e.thumb(root, "066_densitymodify", "DensityModify", main="j066_map_masked.mrc") == got
    for f in snap.iterdir():                                         # only a mask and a half map left: no picture
        if not any(k in f.name for k in ("mask_", "half2", "particles", "local_b")):
            f.unlink()
    assert e2e.thumb(root, "066_densitymodify", "DensityModify", main="j066_map_masked.mrc") == ""
    put("j066_localres_filtered_None_1_2_r3", "j066_localres_filtered.mrc", now)   # a filtered map is a map
    assert e2e.thumb(root, "066_densitymodify", "DensityModify") == "data/066/snapshots/j066_localres_filtered_None_1_2_r3.png"
    m = tmp_path / "data" / "070" / "snapshots"                      # a MaskCreate job: its mask is its picture
    m.mkdir(parents=True)
    (m / "mask_None_1_2_r3.png").write_bytes(b"x")
    assert e2e.thumb(root, "070_maskcreate", "MaskCreate") == "data/070/snapshots/mask_None_1_2_r3.png"
    (m / "j070_localres_None_1_2_r3.png").write_bytes(b"x")         # a newer volume of another kind: still the mask
    os.utime(m / "mask_None_1_2_r3.png", (now - 100, now - 100))
    assert e2e.thumb(root, "070_maskcreate", "MaskCreate") == "data/070/snapshots/mask_None_1_2_r3.png"
    d = tmp_path / "data" / "071" / "snapshots"                      # the deposition export's half maps and mask
    d.mkdir(parents=True)
    for stem in ("emd_1234_half_map_1_None_1_2_r3", "emd_1234_msk_1_None_1_2_r3"):
        (d / f"{stem}.png").write_bytes(b"x")
    assert e2e.thumb(root, "071_deposition", "Deposition") == ""


def test_endpoint_does_not_rewalk(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from celeris.webapp import create
    p = Project(str(tmp_path / "p"))
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root), follow_redirects=False)
    assert c.get("/api/project/e2e").json()["route"] == []
    j = p.new_job("Import", dict(movies="x"), [], "a")
    p.set_status(j, "finished", dict(movies=3))
    calls = []
    orig = e2e.thumb
    monkeypatch.setattr(e2e, "thumb", lambda *a, **k: calls.append(a) or orig(*a, **k))
    walks = []
    monkeypatch.setattr(os, "walk", lambda *a, **k: walks.append(a) or iter(()))
    for _ in range(3):
        d = c.get("/api/project/e2e").json()
    assert d["route"][0]["out"] == 3 and d["funnel"][0]["unit"] == "movies"
    assert len(calls) == 1 and walks == []                          # a picture looked for once; no walking on a poll
    calls.clear()
    for _ in range(3):
        d = c.get("/api/project/overview").json()
    assert d["target"] == j.id and d["suggest"] == j.name
    assert calls == [] and walks == []                            # the overview never asks for thumbnails


def test_helical_symmetry_stage_by_what_it_holds():
    """A Helical symmetry job on filament segments alone (no map searched) is with the 2D classes; one that searched a
    map (finished: its best family in the summary; queued: a map given, map_search on) with the final maps."""
    seg = _job(10, "HelicalSymmetry", [5], params=dict(segments=5))
    done = _job(11, "HelicalSymmetry", [8], params=dict(map=8))
    queued = _job(12, "HelicalSymmetry", [8], status="queued", params=dict(map=8))
    off = _job(13, "HelicalSymmetry", [8], status="queued", params=dict(map=8, map_search=False))
    two_d, final = e2e.STAGE_OF["Class2D"], e2e.STAGE_OF["Sharpen"]
    assert e2e.stage_of(seg, dict(routes=["layer_lines", "scan"])) == two_d
    assert e2e.stage_of(done, dict(routes=["map_search"], rise_a=4.75, twist_deg=-1.2)) == final
    assert e2e.stage_of(queued, {}) == final and e2e.stage_of(off, {}) == two_d
    assert e2e.stage_of(_job(14, "Sharpen", [8]), {}) == final
    rows, summ = _chain()
    rows.append(seg)
    summ[10] = dict(routes=["layer_lines"])
    d = e2e.overview(rows, summ, target=10)
    assert next(j for j in d["route"] if j["id"] == 10)["stage"] == two_d


def _class_branch(class_output: bool):
    """A CtfRefine of class 4 of a Class3D of symmetry copies (126,851 particles, 380,553 copies), then LocalRefine
    with poses from the SymExpand and a DensityModify of it: made with class_output (class 4's 22,990 particles go on)
    or before it (all 126,851 went on, the LocalRefine ran on every copy)."""
    rows, summ = _chain()
    rows += [_job(10, "SymExpand", [4, 8]), _job(11, "Class3D", [4, 8]),
             _job(12, "CtfRefine", [11, 4], params=dict(cls=4, class_output=class_output)),
             _job(13, "LocalRefine", [12, 10]), _job(14, "DensityModify", [13])]
    n, rows3 = (22990, 68970) if class_output else (126851, 380553)
    summ.update({10: dict(particles=126851, rows=380553, copies=3),
                 11: dict(particles=126851, rows=380553, classes=5),
                 12: dict(particles=n, refined=22990),
                 13: dict(particles=rows3, particles_used=int(rows3 * 0.9), images=n, resolution_a=2.6),
                 14: dict(resolution_a=2.4)})
    return rows, summ


def test_home_overview_particles_behind_the_map_of_a_class_branch():
    """The Particles card: the particles behind the 3D map card's map (the DensityModify's LocalRefine), each once with
    the copies apart, naming that job - not the newest particle job's count (a CtfRefine of one class made before
    class_output read 22,990 while the map came from 126,851)."""
    for co, n, rows3 in ((True, 22990, 68970), (False, 126851, 380553)):
        rows, summ = _class_branch(co)
        d = e2e.home_overview(rows, summ, target=14)
        cards = {c["key"]: c for c in d["stages"]}
        assert cards["d3"]["job"] == "014_densitymodify"
        p = cards["ptc"]
        assert p["value"] == n and p["job"] == "013_localrefine", p
        assert p["unit"] == f"particles ({rows3:,} copies)"
        by = {j["n"]: j for j in e2e.overview(rows, summ, target=14)["route"]}
        assert by["012"]["out"] == n and by["012"]["came"] == 126851      # what the CtfRefine passes on
        assert by["013"]["out"] == n and by["013"]["copies"] == rows3     # particles once, copies apart
        assert by["011"]["out"] == 126851 and by["011"]["copies"] == 380553
        assert all(j["kept"] is None or j["kept"] <= 100 for j in by.values())
        fun = e2e.overview(rows, summ, target=14)["funnel"]
        assert fun[-1]["out"] == n and fun[-1]["unit"] == "particles"
    rows, summ = _class_branch(True)                     # the branch's map is the Class3D's: its particles
    d = e2e.home_overview(rows[:-2], summ, target=12)
    p = next(c for c in d["stages"] if c["key"] == "ptc")
    assert p["value"] == 126851 and p["job"] == "011_class3d" and p["unit"] == "particles (380,553 copies)"
    rows, summ = _chain()                                # no map on the branch: the newest particle job's count
    d = e2e.home_overview(rows[:6], summ, target=6)
    p = next(c for c in d["stages"] if c["key"] == "ptc")
    assert p["value"] == 4900 and p["job"] == "004_extract" and p["unit"] == ""


def test_thumb_job_over_999_and_largest_class(tmp_path):
    """Job 1000's folders are data/1000 and jobs/1000_...; a job with classes shows its largest class's map (main), not
    the class map viewed last, and no other class when that one has no snapshot."""
    import json
    import time
    root = str(tmp_path)
    snap = tmp_path / "data" / "1000" / "snapshots"
    snap.mkdir(parents=True)
    now = time.time()
    for stem, vol, t in (("class02_map_2_1_2_r3", "class02_map.mrc", now - 60), ("class01_map_1_1_2_r3", "class01_map.mrc", now)):
        (snap / f"{stem}.png").write_bytes(b"x")
        (snap / f"{stem}.json").write_text(json.dumps({"file": vol}))
        os.utime(snap / f"{stem}.png", (t, t))
    got = e2e.thumb(root, "1000_class3d_k2", "Class3D", main="class02_map.mrc")
    assert got == "data/1000/snapshots/class02_map_2_1_2_r3.png"
    (snap / "class02_map_2_1_2_r3.png").unlink()
    assert e2e.thumb(root, "1000_class3d_k2", "Class3D", main="class02_map.mrc") == ""
    (snap / "class02_map_nomask_2_1_2_r3.png").write_bytes(b"x")     # the same class unmasked: still its picture
    (snap / "class02_map_nomask_2_1_2_r3.json").write_text(json.dumps({"file": "class02_map_nomask.mrc"}))
    assert e2e.thumb(root, "1000_class3d_k2", "Class3D", main="class02_map.mrc") == \
        "data/1000/snapshots/class02_map_nomask_2_1_2_r3.png"


def test_e2e_picture_found_once_a_snapshot_is_cached(tmp_path):
    """The End to end page's picture cache: a miss is looked for again once the job's snapshot folder changes (it was
    kept until the catalog row changed)."""
    import json
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from celeris.webapp import create
    p = Project(str(tmp_path / "p"))
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root), follow_redirects=False)
    j = p.new_job("Refine3D", dict(sym="C1"), [], "r")
    p.set_status(j, "finished", dict(resolution_a=3.0))
    assert c.get("/api/project/e2e").json()["thumbs"] == {}
    snap = os.path.join(p.root, "data", j.name.split("_")[0], "snapshots")
    os.makedirs(snap, exist_ok=True)
    open(os.path.join(snap, "map_None_1_2_r3.png"), "wb").write(b"x")
    json.dump({"file": "map.mrc"}, open(os.path.join(snap, "map_None_1_2_r3.json"), "w"))
    t = c.get("/api/project/e2e").json()["thumbs"]
    assert list(t.values()) == [f"data/{j.name.split('_')[0]}/snapshots/map_None_1_2_r3.png"]
