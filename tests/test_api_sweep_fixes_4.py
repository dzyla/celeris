# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""API and numerical regression tests. CPU only, seconds.

    pytest -q tests/test_api_sweep_fixes_4.py
"""
import os

from celeris import clearing


def test_rebuild_after_a_second_clear_takes_the_mark_off(tmp_path):
    """A job cleared, run again (rerun_after_clear done), cleared again and rebuilt: the earlier run again's finished
    record must not keep the new clear mark on."""
    from test_clearing import _file, build
    prj, J = build(str(tmp_path))
    ex = J["ex"]
    q = lambda *a: None
    clearing.clear(prj, [ex.id], confirm=2, log=q)
    clearing.run_again(prj, ex.id, log=q)
    for n, b in (("m0", 250_000), ("m1", 150_000)):
        _file(os.path.join(ex.data_path, "Particles", f"{n}.mrcs"), b)
    prj.update_params(prj.job(ex.id), purged=False)
    prj.set_status(prj.job(ex.id), "finished", {})
    assert clearing.after_run(prj, ex.id)["done"]
    clearing.clear(prj, [ex.id], confirm=2, log=q)                    # cleared a second time
    assert prj.job(ex.id).params["rerun_after_clear"]["done"]
    for n, b in (("m0", 250_000), ("m1", 150_000)):
        _file(os.path.join(ex.data_path, "Particles", f"{n}.mrcs"), b)
    prj.update_params(prj.job(ex.id), purged=False)
    assert clearing.rebuilt(prj, ex.id)
    j = prj.job(ex.id)
    assert "cleared" not in j.params and clearing.state(j) is None
    clearing.refuse_cleared_inputs(prj, "Class2D", {"particles": ex.id}, [ex.id])      # not refused


def test_auto_version_past_the_history_cap_and_after_an_undo(monkeypatch):
    """auto_version counted len(history): it stays at MAX_HISTORY once _fold caps it, and an undo + a new accept gave
    the count of the last version back, so neither made a version again."""
    import time
    import types
    from celeris import modelzone as mz
    saved = []

    def save(eng, auto=False, **k):
        saved.append(len(eng.history))
        eng._last_version = (time.time(), mz._changes(eng))
        return dict(auto=auto)
    monkeypatch.setattr(mz, "save_version", save)
    eng = types.SimpleNamespace(history=[], future=[], folded=0, base_model=None, pending=None, live=None,
                                build_open=None, _opened=time.time(), _revision_serial=0)   # (undo counts revisions)
    eng.edit_count = types.MethodType(mz.ZoneEngine.edit_count, eng)
    eng._do = lambda p, side: None
    eng._result = lambda p, info, side: {}

    def accept():
        eng.history.append(dict(what="e"))
        if len(eng.history) > mz.MAX_HISTORY:             # (_fold: the oldest entry into the base model)
            eng.history.pop(0)
            eng.folded += 1
        return mz.auto_version(eng)
    for _ in range(mz.MAX_HISTORY + 3 * mz.AUTO_EVERY):
        accept()
    assert len(saved) >= (mz.MAX_HISTORY + 3 * mz.AUTO_EVERY) // mz.AUTO_EVERY     # versions past the cap too
    n = len(saved)
    for _ in range(mz.AUTO_EVERY - 1):
        accept()
    mz.ZoneEngine.undo(eng)
    assert accept() is not None and len(saved) == n + 1         # undo + accept: a change, counted


def test_survey_host_names_cannot_add_scheduler_lines():
    """A project lane (no command fields: no approval) whose GPU survey names a 'node' with a line break: the Slurm
    --exclude of the other nodes carried it into the script as a #SBATCH line of its own."""
    from celeris import lanes as L
    evil = "z\n--export=ALL,LD_PRELOAD=/proj/x.so"
    lane = L.normalize(dict(name="p", kind="slurm", hosts=["n1", "n2"], gpu_survey=dict(scheduler=dict(
        nodes=[dict(host="n1"), dict(host="n2"), dict(host="n3"), dict(host=evil)]))))
    script = L.render(L.template_of(lane), L.values(lane, "echo hi", "job", "/tmp/log", "/tmp"))
    assert "LD_PRELOAD" not in script and "#SBATCH --exclude=n3" in script
    assert evil not in L.scheduler_hosts(lane)


def test_density_sided_normals_agree_on_a_near_vertical_membrane():
    """The point normals are line angles mod pi: a near-vertical membrane's split between ~0 and ~pi, so the density
    side probe mixed both sides and one flip left the outward normals pointing both ways along the line."""
    import math
    import numpy as np
    from celeris import membranes2d as M
    p, wa = M.TraceParams(), 5.0
    img = np.zeros((400, 400), np.float32)
    img[:, 200:] = 1.0                                  # dense to +x of the line: outside is -x
    y = np.arange(50, 350) * wa
    nang = np.where(np.random.default_rng(0).random(len(y)) < 0.5, 0.02, math.pi - 0.02)
    ang, rec = M._orient(np.c_[np.full_like(y, 1000.0), y], nang, img, wa, wa, p)
    assert rec["sides"] == "density" and rec["contrast"] > 0.9
    assert np.all(np.cos(np.radians(ang)) < -0.99)


def test_refresh_keeps_the_sharpening_numbers_in_the_summary(monkeypatch):
    """refresh_fsc returns the summary's own fsc_refreshed record; _refresh popped "sharpened" from it, so the summary
    _redraw_rest writes lost the re-sharpening's numbers."""
    import types
    from celeris import refreshdiag as rd
    s = {}

    def refresh_fsc(prj, job, s_, **k):
        rec = dict(date="d", sharpened=dict(bfactor_before=-80, bfactor=-95))
        s_["fsc_refreshed"] = rec
        return rec
    written = []
    monkeypatch.setattr(rd, "refresh_fsc", refresh_fsc)
    monkeypatch.setattr(rd, "_redraw_rest", lambda prj, job, s_, log, done: written.append(s_) or done)
    monkeypatch.setattr(rd, "_write_record", lambda *a, **k: None)
    prj = types.SimpleNamespace(summary_of=lambda job: s)
    job = types.SimpleNamespace(name="j", path="/nonexistent", find=lambda n: None)
    done = rd._refresh(prj, job, lambda *a: None, sharpen=True, fsc=True, only_fsc=False)
    assert done["sharpened"]["bfactor"] == -95 and "sharpened" not in done["fsc"]
    assert written[0]["fsc_refreshed"]["sharpened"]["bfactor"] == -95


def test_uninformative_particles_left_out_without_deconvolution(tmp_path):
    """deconvolve off with stored posterior sds: particles with posterior variance > MAX_POST_VAR were said to be left
    out, but only their noise variance (discarded without deconvolution) marked them, so their unshrunk coordinates
    (up to 1000 x E[z]) went into the landscape."""
    import numpy as np
    from celeris import statepath as sp
    from test_statepath import _project
    prj, mj, k, uid = _project(tmp_path / "p")
    t = prj.table(mj, "particles").read()
    sd = np.asarray(t["mode_1_sd"], np.float32).copy()
    sd[:20] = np.sqrt(0.9995)                           # 20 particles carrying nothing about the mode
    z = np.asarray(t["mode_1"], np.float32).copy()
    z[:20] = 2.0
    movie = (np.arange(len(uid)) // 30).astype(np.int64) + 1
    prj.table(mj, "particles").write(dict(uid=uid, mode_1=z, mode_1_sd=sd), movie)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False, deconvolve=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    assert summ["used"] == len(uid) - 20


def test_soft_pose_particle_with_nonfinite_likelihood_gets_no_weight(tmp_path):
    """Soft pose: a particle whose likelihood is not finite was parked at weight 1 in class 0 (cpost 100 % class 0, its
    CTF^2 and a count in the class sums); the hard-pose path gives it weight 0."""
    import mrcfile
    import numpy as np
    from celeris.engine import Classifier2D, Params
    from celeris.sources import open_source
    x = np.random.default_rng(0).standard_normal((400, 48, 48)).astype(np.float32)
    f = str(tmp_path / "p.mrcs")
    with mrcfile.new(f) as m:
        m.set_data(x)
        m.voxel_size = 4.0
    clf = Classifier2D(open_source(f), Params(diameter_a=120, max_res_a=12, n_iter=3, n_full_iter=1, hard_pose=False,
                                            polarity=1), log=lambda *a: None)
    clf._wait_loaded(400)
    clf.data[3] = float("inf")                          # (past the loader's blanking: a likelihood that is not finite)
    clf.run(n_classes=4, seed=0)
    assert np.asarray(clf.cpost[3], float).sum() == 0 and float(clf.maxprob[3]) == 0
    assert np.isfinite(clf.class_images()).all()


def test_matrix_to_euler_round_trip_at_tilt_180():
    """matrix_to_euler's degenerate branch used tilt 0's formula at tilt 180 too: psi came out 180 deg off (RELION's
    convention splits on the sign of A22). Other poses unchanged."""
    import torch
    from celeris.abinitio import euler_to_matrix, matrix_to_euler
    rot = torch.tensor([30.0, 30.0, 30.0, -70.0, 10.0])
    tilt = torch.tensor([180.0, 179.995, 0.0, 90.0, 37.0])
    psi = torch.tensor([50.0, 50.0, 50.0, 120.0, -15.0])
    A = euler_to_matrix(rot, tilt, psi)
    r, t, p = matrix_to_euler(A)
    assert torch.allclose(euler_to_matrix(r, t, p), A, atol=5e-4)
    assert abs(float(p[0]) - 20.0) < 1e-3 and abs(float(p[2]) - 80.0) < 1e-3


def test_membrane_segmentation_found_by_the_whole_series_name(tmp_path, monkeypatch):
    """The learned picker's per-series segmentation was found by substring: for TS_1 the folder's sorted TS_10_seg.mrc
    came first, and with no file of its own TS_1 took TS_10's."""
    import types
    import mrcfile
    import numpy as np
    import pytest
    import torch
    from celeris import tomo_pick as tp
    from celeris import tomonet
    for k, nm in enumerate(("TS_10_seg", "TS_1_seg", "TS_2")):
        with mrcfile.new(str(tmp_path / f"{nm}.mrc")) as m:
            m.set_data(np.full((2, 2, 2), k, np.float32))
    monkeypatch.setattr(tomonet, "segmentation_distance", lambda seg, shape, d, dev: torch.as_tensor(seg))
    tomo = types.SimpleNamespace(data=torch.zeros(1), shape=(2, 2, 2))
    s = types.SimpleNamespace(membranes=str(tmp_path))
    which = lambda name: float(tp._membrane_channel(None, s, name, tomo, 10.0).flatten()[0])
    assert which("TS_1") == 1 and which("TS_10") == 0 and which("TS_2") == 2
    with pytest.raises(ValueError, match="no segmentation"):
        which("TS_3")
