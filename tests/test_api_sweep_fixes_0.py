# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""API regression tests across modules (each test names its module)."""
import os

import numpy as np
import pytest


def test_deposition_movies_missing_keeps_micrographs_and_particles(tmp_path, monkeypatch):
    """deposition.empiar_imagesets: an Import whose movies cannot be listed skipped the whole entry (its MotionCtf's
    micrographs and the final refinement's particles too); now only the movie set is left out."""
    from test_deposition import _with_files
    from celeris import deposition as dp
    p, j = _with_files(tmp_path)
    entries = [dict(jobs=[j["imp"], j["mc"]], src=j["r"])]
    sets, _rows, _notes = dp.empiar_imagesets(p, entries, sizes=False)
    dirs = {s["directory"] for s in sets}
    assert {"/data/movies", "/data/micrographs", "/data/particles"} <= dirs
    monkeypatch.setattr(type(p), "movies", lambda self, *a, **k: (_ for _ in ()).throw(OSError("catalog")))
    sets, _rows, _notes = dp.empiar_imagesets(p, entries, sizes=False)
    dirs = {s["directory"] for s in sets}
    assert "/data/movies" not in dirs and {"/data/micrographs", "/data/particles"} <= dirs


def test_live_class2d_waits_when_the_gate_passes_too_few(tmp_path, monkeypatch):
    """jobs_class2d._live_class2d: before its first round, a gate that left fewer particles than a round needs made the
    loop go round again at once (its first round stays `due`): a busy loop over the particle source. It now waits a poll
    between looks."""
    import threading
    import time
    from test_live_continuous import _FakeRun, _chain, _project, _wait
    from celeris import jobs as J
    from celeris import jobs_class2d
    from celeris import livesession as L
    p, imp, _folder, _rng = _project(tmp_path)
    mc, pk, ex = _chain(p, imp, live=False)
    _FakeRun(p, per=30)(p, [p.job(mc.id), p.job(pk.id), p.job(ex.id)], [int(m) for m in p.movies()["id"]])
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    p.set_status(p.job(ex.id), "running", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L.set_stage(p, "class2d", state="running", options=dict(min_particles=50, step=30, every_s=3600,
                                                             settings=dict(n_classes=100)))    # needs 200: 60 there
    L.tick(p)
    c2 = p.job(int(p.jobs("Class2D")["id"].iloc[0]))
    for mod in (J, jobs_class2d):
        monkeypatch.setattr(mod, "LIVE_2D_POLL_S", 0.2)
    s = J.settings_of(c2, J.Class2DSettings)
    logs, out = [], {}

    def run():
        try:
            out.update(J._live_class2d(p, p.job(c2.id), s, {}, time.time(), logs.append) or {})
        except Exception as e:                                  # noqa: BLE001
            out["error"] = repr(e)
    p.set_status(p.job(c2.id), "running", {})
    th = threading.Thread(target=run, daemon=True)
    th.start()
    _wait(lambda: any("pass the gate" in x for x in logs) or "error" in out, what="the gate's first look")
    time.sleep(1.0)
    looks = sum("pass the gate" in x for x in logs)
    p.set_status(p.job(ex.id), "finished", {})
    p.update_params(p.job(c2.id), live_end=True)
    th.join(30)
    assert "before its first round" in out.get("error", "before its first round"), out    # (ended with no round)
    assert looks <= 8, f"{looks} looks at the particles in ~1 s"


def test_mapscore_smaller_map_on_an_odd_box():
    """mapscore.Scorer: a map smaller than the particles' box was padded symmetrically to the working box, one pixel too
    many when the box is odd (47 px: 48), and the template spectra did not broadcast with the low-pass."""
    import torch
    from celeris.engine import Optics
    from celeris.mapscore import Scorer
    vol = np.random.default_rng(0).normal(size=(32, 32, 32)).astype(np.float32)
    opt = Optics(300.0, 2.7, 0.1, no_ctf=True)
    sc = Scorer(vol, 4.0, 47, 4.0, opt, diameter_a=100, res_a=8, n_dirs=4, psi_step=90, shift_a=8,
                dev=torch.device("cpu"))
    assert sc.bw == 47 and tuple(sc.Ft.shape[1:]) == (47, 24)
    x, r = sc.prepare(torch.randn(3, 47, 47), torch.zeros(3, 6), torch.Generator().manual_seed(0))
    assert sc.score(x).shape[0] == 3


def test_place_na_chain_ids_are_new_and_distinct():
    """modelna.place_na: a given chain was not kept out of the free ids, so a duplex's second strand took it too (both
    strands chain Q, residues 1..n twice), and a chain already in the model was taken as well (its 1..n twice)."""
    import torch
    from test_modelbuild import heavy
    from test_modelrefine import APIX, RES, SILENT, frag, synth
    from celeris import modelna as mna
    from celeris import modelzone as mz
    m = heavy(frag("protein"))
    v, o = synth(m)
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    have = str(np.asarray(m.chain).astype(str)[0])
    with pytest.raises(ValueError, match="already in the model"):
        mna.place_na(eng, np.asarray(m.xyz, float).mean(0), "GCGATC", "dna", duplex=True, chain=have)
    d = mna.place_na(eng, np.asarray(m.xyz, float).mean(0) + 20.0, "GCGATC", "dna", duplex=True, chain="Q")
    ch = d["search"]["chains"]
    assert ch[0] == "Q" and len(set(ch)) == 2 and have not in ch


def test_record_lock_released_when_the_lock_file_fails(tmp_path):
    """records._record_lock: an OSError opening records/.lock (here records/ is a file) left the process-wide lock
    held, so every later signature of the process waited for ever."""
    from types import SimpleNamespace
    from celeris import records
    (tmp_path / "records").write_text("not a folder", encoding="utf-8")
    prj = SimpleNamespace(root=str(tmp_path))
    with pytest.raises(OSError):
        with records._record_lock(prj):
            pass
    assert records._lock.acquire(timeout=1)
    records._lock.release()


def test_adopt_marks_a_file_only_once_merged(tmp_path, monkeypatch):
    """userprojects.adopt: when the merge was not written (the user's list unreadable for a moment, the lock busy) the
    older list was still marked adopted, so it was never merged."""
    import json
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_PROJECTS", raising=False)
    from celeris import userprojects as up
    up.add(str(tmp_path / "a"))
    old = tmp_path / "workdir" / "projects.json"
    old.parent.mkdir()
    old.write_text(json.dumps(dict(projects=[dict(root=str(tmp_path / "c"), opened=1.0)])), encoding="utf-8")
    real = up._read_for_change
    monkeypatch.setattr(up, "_read_for_change", lambda *a: None)         # (a network file system's transient error)
    up.adopt(str(old))
    monkeypatch.setattr(up, "_read_for_change", real)
    assert "c" not in [os.path.basename(x["root"]) for x in up.read()]
    up.adopt(str(old))
    assert "c" in [os.path.basename(x["root"]) for x in up.read()]
