# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking on denoised (and wedge-filled) tomograms, by every route a user takes (CPU-capable):

- a Denoise job of tomograms (or a TomoDewedge job) is a tomograms input of TomoPick and TomoHandPick: the job
  chooser lists it (a Denoise of micrographs is not), the job is made on the TomoReconstruct behind it with tomogram
  denoised / wedge_filled and that very job's copies (not the newest one), runs, and the API takes it the same way;
  before, only "Pick in: Denoised copies" on the TomoReconstruct job did, and a Denoise job given as the input was
  refused ("must be a TomoReconstruct/TomoAlign/TomoImport/TomoMotionCtf job");
- a Denoise job page's next steps offer picking in its tomograms;
- a TomoPick queued on a Denoise job that is still running is made (it waits for it) and refuses at run a series the
  job did not denoise;
- filament picking reads the copy too (it was refused: "template, blob and spheres picking only");
- the hand picker and the tomogram viewer of a job made from a Denoise job show that job's copy.

    CELERIS_DEVICE=cpu pytest -q tests/test_tomo_pick_denoised.py
"""
import os
import sys

import mrcfile
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_tomo_pick_extract import APIX, ball  # noqa: E402
from test_tomo_pick_null import _project  # noqa: E402

from celeris import denoise as dn  # noqa: E402
from celeris import jobinputs, jobs, tomojobs, tomoview  # noqa: E402
from celeris import tomo_pick as tk  # noqa: E402

COPY_BALLS = [(40, 90, 18), (90, 95, 22), (64, 60, 20)]
BLOB = dict(mode="blob", diameter_a=80.0, ctf=False, threshold=0.3)


def _write_copy(P, j, vol, apix=APIX, name="TS_p"):
    os.makedirs(os.path.join(j.data_path, "Tomograms"), exist_ok=True)
    with mrcfile.new(os.path.join(j.data_path, "Tomograms", name + ".mrc"), overwrite=True) as m:
        m.set_data(np.asarray(vol, np.float32))
        m.voxel_size = apix


def _write_balls(P, j):
    """Its copy: other particles than the raw tomogram's (dark), binned 2x (as test_tomo_pick_null's)."""
    import torch
    from celeris.denoise import fourier_bin
    cv = np.zeros((40, 128, 128), np.float32)
    for c in COPY_BALLS:
        ball(cv, c, 4.0, -1.0)
    v, a = fourier_bin(torch.as_tensor(cv), APIX, 2 * APIX)
    _write_copy(P, j, v.numpy(), a)


def _real_denoise(P, rec):
    """A real Denoise job of rec run with an (untrained: identity) network: its copies as the job writes them."""
    net = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "net")     # (as a job that trained it)
    dn.save_network(os.path.join(P.job(net.id).path, dn.NET_FILE), dn.UNet(3, 4, 2), dict(dim=3, apix=APIX))
    P.set_status(P.job(net.id), "finished", dict(denoised=0))
    dj = jobs.new_job(P, "Denoise", dict(tomograms=rec.id), dict(network=net.id))
    assert dn.run_denoise(P, dj, log=lambda *a: None)["denoised"] == 1
    return P.job(dj.id)


def _found(P, j, balls, tol=25.0):
    allp = tk.load_picks(P, j, keep_only=False)[0]
    top = np.argsort(-allp["score"])[:len(balls)]
    got = np.c_[allp["x_a"], allp["y_a"], allp["z_a"]][top]
    want = np.array([[(c[0] - 64) * APIX, (c[1] - 64) * APIX, (c[2] - 20) * APIX] for c in balls])
    return (np.linalg.norm(want[:, None] - got[None], axis=-1).min(1) < tol).all()


def test_a_denoise_job_is_a_tomograms_input(tmp_path):
    P, rec = _project(tmp_path, [(30, 30, 20), (98, 30, 20)])
    reg = tomojobs.tomo_registry()
    dj = _real_denoise(P, rec)
    _write_balls(P, dj)              # (its copy holds other particles: only reading it finds them)
    newer = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "newer")  # a newer finished one: not the one chosen
    _write_copy(P, newer, np.zeros((40, 128, 128), np.float32))
    P.set_status(newer, "finished", dict(denoised=1))
    mics = P.new_job("Denoise", dict(micrographs=rec.id), [rec], "mics")  # (a Denoise of micrographs: never listed)
    P.set_status(mics, "finished", dict(denoised=1))
    for typ in ("TomoPick", "TomoHandPick"):
        names = [c["name"] for c in jobinputs.candidates(P, typ, "tomograms")]
        assert dj.name in names and newer.name in names and rec.name in names and mics.name not in names, names
        with pytest.raises(ValueError, match="micrographs"):
            tomojobs.new_job(P, typ, dict(tomograms=mics.id), dict(BLOB) if typ == "TomoPick" else {})
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB)).id)
    assert j.params["tomograms"] == rec.id and j.params["tomogram"] == "denoised" and j.params["tomogram_job"] == dj.id
    assert {rec.id, dj.id} <= {int(k) for k in j.inputs} and j.name.endswith("_dn")
    s = reg["TomoPick"].run(P, j)
    assert s["tomogram"] == "denoised" and s["tomogram_job"] == dj.name and _found(P, j, COPY_BALLS)
    # a Denoise input says what to pick in: a value left from another input does not count
    j2 = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB, tomogram="wedge_filled")).id)
    assert j2.params["tomogram"] == "denoised" and j2.params["tomogram_job"] == dj.id
    # a TomoDewedge job the same way (wedge_filled)
    wj = P.new_job("TomoDewedge", dict(tomograms=rec.id), [rec], "dw")
    _write_balls(P, wj)
    P.set_status(wj, "finished", dict(dewedged=1))
    jw = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=wj.id), dict(BLOB)).id)
    assert jw.params["tomogram"] == "wedge_filled" and jw.params["tomogram_job"] == wj.id and jw.name.endswith("_dw")
    # the Python API: the same input
    import celeris as cel
    r = cel.open(P.root).tomo_pick(tomograms=dj.id, inline=True, **BLOB)
    assert r.summary["tomogram_job"] == dj.name and P.job(r.id).params["tomograms"] == rec.id
    # the Denoise job's next steps: picking in its tomograms, by hand too
    nxt = {(x["type"], (x.get("inputs") or {}).get("tomograms")) for x in jobinputs.suggest_next(P, dj.id, limit=20)}
    assert ("TomoPick", dj.id) in nxt and ("TomoHandPick", dj.id) in nxt, nxt


def test_hand_picking_on_a_denoise_job_shows_its_copy(tmp_path):
    P, rec = _project(tmp_path, [(30, 30, 20)])
    dj = _real_denoise(P, rec)
    newer = _real_denoise(P, rec)                   # the newest: what the page of a plain TomoHandPick would show
    h = P.job(tomojobs.new_job(P, "TomoHandPick", dict(tomograms=dj.id), {}).id)
    assert h.params["tomograms"] == rec.id and h.params["tomogram_job"] == dj.id and h.params["tomogram"] == "denoised"
    assert h.status == "waiting"
    t = tomoview.tomograms(P, h)["TS_p"]
    assert t["denoise_job"] == dj.name and t["denoised"].startswith(dj.data_path), t
    plain = P.job(tomojobs.new_job(P, "TomoHandPick", dict(tomograms=rec.id), {}).id)
    assert tomoview.tomograms(P, plain)["TS_p"]["denoise_job"] == newer.name
    # a TomoPick of the copy shows the copy it picked in
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB)).id)
    assert tomoview.tomograms(P, j)["TS_p"]["denoise_job"] == dj.name


def test_queued_on_a_running_denoise_and_series_it_did_not_denoise(tmp_path):
    P, rec = _project(tmp_path, [(30, 30, 20)])
    reg = tomojobs.tomo_registry()
    dj = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "running")
    P.set_status(dj, "running")
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB)).id)     # made: it waits for it
    assert j.params["tomogram_job"] == dj.id and dj.id in {int(k) for k in j.inputs}
    P.set_status(P.job(dj.id), "finished", dict(denoised=0))     # ... which ended without TS_p
    with pytest.raises(ValueError, match="no copy of TS_p"):
        reg["TomoPick"].run(P, j)
    # (made on a finished one without the series: refused when made, as with the setting)
    with pytest.raises(ValueError, match="no copy of TS_p"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB))


def test_filament_picking_reads_the_copy(tmp_path):
    """Filaments only in the copy (the tilt images hold noise alone): picked there, not in the raw tomogram."""
    import shutil
    from filament_sim import match, simulate_images
    from test_tomo_filament import APIX as FA, TILTS, WIDTH
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    from test_tomo_pick_extract import write_relion_series
    shape = (48, 160, 160)
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    recs = []
    for k, fil in enumerate((False, True)):         # noise alone; the same series with filaments
        ims, A, shifts, paths, _ = simulate_images(shape, FA, WIDTH, noise=8.0, seed=2, filaments=fil)
        star = write_relion_series(str(tmp_path / f"rel{k}"), "TS_f", ims, TILTS, shifts, 25000.0, FA,
                                   (shape[2], shape[1], shape[0]))
        j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
        r = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=FA, thickness_a=shape[0] * FA,
                                                                            halves=False,
                                                                            size_a=(shape[2] * FA, shape[1] * FA)))
        reg["TomoReconstruct"].run(P, r)
        recs.append(r)
    rec = recs[0]
    dj = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "fil")   # its copy: the tomogram with the filaments
    os.makedirs(os.path.join(dj.data_path, "Tomograms"), exist_ok=True)
    shutil.copy(P.abs(TiltSeriesSet.load(P, recs[1].id).series[0]["tomogram"]["path"]),
                os.path.join(dj.data_path, "Tomograms", "TS_f.mrc"))
    P.set_status(dj, "finished", dict(denoised=1))
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(mode="filament", filament_width_a=WIDTH)).id)
    assert j.params["tomogram"] == "denoised"
    s = reg["TomoPick"].run(P, j)
    pk = tk.load_picks(P, j)[0]
    X = np.c_[pk["x_a"], pk["y_a"], pk["z_a"]] / FA + np.array([shape[2], shape[1], shape[0]]) // 2
    recall, precision, per = match(X, np.asarray(pk["sphere"]), paths, 2.0)
    assert s["tomogram_job"] == dj.name and recall > 0.8 and precision > 0.8, (recall, precision, s)
    # on the raw tomograms (no filaments there) the same job finds next to nothing
    jr = tomojobs.new_job(P, "TomoPick", dict(tomograms=rec.id), dict(mode="filament", filament_width_a=WIDTH))
    assert reg["TomoPick"].run(P, jr)["picks"] < 0.2 * s["picks"]


def test_dashboard_form_routes(tmp_path, monkeypatch):
    """The form's own calls: the chooser (/api/project/candidates) lists the Denoise job, /api/project/new makes the
    TomoPick on it (queued: nothing starts it here)."""
    import time
    from fastapi.testclient import TestClient
    from celeris import webapp
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris import scheduler as _sch          # the dashboard's queue starts nothing here (a queued TomoPick it
    monkeypatch.setattr(_sch, "next_job", lambda *a, **k: None)    # started could not be edited: a flaky refusal)
    P, rec = _project(tmp_path, [(30, 30, 20)])
    dj = _real_denoise(P, rec)
    c = TestClient(webapp.create(str(tmp_path / "wd"), P.root))
    h = {"X-Celeris-Project": P.root}
    for typ in ("TomoPick", "TomoHandPick"):
        r = c.get("/api/project/candidates", params=dict(type=typ, input="tomograms"), headers=h)
        assert r.status_code == 200 and dj.name in [x["name"] for x in r.json()], r.text
    r = c.post("/api/project/new", json=dict(type="TomoPick", inputs={"tomograms": dj.name}, settings=dict(BLOB)),
               headers=h)
    assert r.status_code == 200, r.text
    for _ in range(100):                             # (made as a task: the answer may come before the job)
        made = list(P.jobs("TomoPick")["id"])
        if made:
            break
        time.sleep(0.1)
    assert made, r.text
    j = P.job(int(made[-1]))
    assert j.params["tomograms"] == rec.id and j.params["tomogram"] == "denoised" and j.params["tomogram_job"] == dj.id


def test_rerun_restart_and_change_keep_the_chosen_copy(tmp_path):
    """A TomoPick / TomoHandPick made on a Denoise job keeps that job (not the newest finished Denoise) when it is
    copied (queue_rerun), restarted in place, its settings or inputs changed, reopened in the form (input_refs: the
    form's tomograms input is the Denoise job) or captured as a workflow (its slot is that job). A settings change to
    the other kind of copy is refused for it; on a job made with the setting it takes the other kind's job."""
    from celeris import jobworkflows, scheduler
    from celeris.jobspec import input_refs
    P, rec = _project(tmp_path, [(30, 30, 20)])
    reg = tomojobs.tomo_registry()
    dj = _real_denoise(P, rec)
    _write_balls(P, dj)
    newer = _real_denoise(P, rec)                   # the newest finished one: what re-resolving would take
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=dj.id), dict(BLOB)).id)
    h = P.job(tomojobs.new_job(P, "TomoHandPick", dict(tomograms=dj.id), {}).id)
    for x in (j, h):
        assert x.params["tomograms_input"] == dj.id and x.params["tomogram_job"] == dj.id
        assert input_refs(reg[x.type], x.params)[0] == dj.id          # the form / rerun / change_inputs see dj
    # Copy (a new job with the same inputs and settings)
    for x in (j, h):
        r = P.job(scheduler.queue_rerun(P, x, queue=False).id)
        assert r.id != x.id and r.params["tomograms"] == rec.id, r.params
        assert r.params["tomogram_job"] == dj.id != newer.id and r.params["tomograms_input"] == dj.id, r.params
    P.set_status(j, "queued")                     # (as the form's /api/project/new leaves it)
    # change_inputs with the same input: nothing to make again
    assert scheduler.change_inputs(P, j, {"tomograms": dj.name}).id == j.id
    # change_settings: other values keep the copy; another kind sent is ignored (the input says which, as at make)
    j = scheduler.change_settings(P, j, dict(threshold=0.25))
    assert j.params["tomogram_job"] == dj.id and j.params["threshold"] == 0.25
    for kind in ("wedge_filled", "raw"):
        j = P.job(scheduler.change_settings(P, j, dict(tomogram=kind)).id)
        assert j.params["tomogram"] == "denoised" and j.params["tomogram_job"] == dj.id
    # restart in place after a failed run: the same copy
    P.set_status(j, "failed")
    j = scheduler.restart_in_place(P, j, log=lambda *a: None)
    assert reg["TomoPick"].run(P, P.job(j.id))["tomogram_job"] == dj.name
    # a workflow captured from it: its tomograms slot is the Denoise job
    w = jobworkflows.capture(P, j.id)["workflow"]
    assert [s["from"] for s in w["slots"]] == [dj.name], w["slots"]
    # made with the setting on the TomoReconstruct, then changed to wedge_filled in place: the TomoDewedge job's
    # copies are read (tomogram_job named the Denoise job)
    wj = P.new_job("TomoDewedge", dict(tomograms=rec.id), [rec], "dw")
    _write_balls(P, wj)
    P.set_status(wj, "finished", dict(dewedged=1))
    k = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=rec.id), dict(BLOB, tomogram="denoised")).id)
    assert k.params["tomogram_job"] == newer.id and "tomograms_input" not in k.params
    P.set_status(k, "queued")
    k = scheduler.change_settings(P, k, dict(tomogram="wedge_filled"))
    assert reg["TomoPick"].run(P, P.job(k.id))["tomogram_job"] == wj.name


def test_review_probes(tmp_path):
    """Changing the input of a TomoPick made on Denoise job A to the TomoReconstruct picks raw (not
    the newest Denoise B), to a TomoDewedge job its wedge-filled copies (no refusal); failed / cancelled copy jobs are
    refused; a mode that reads no copies names the TomoReconstruct; a kind changed in place adds its job to the
    inputs; the page uses tomogram_job only of the kind picked in; a hand pick on a copy at another voxel size says
    the page shows the reconstructed tomogram."""
    from celeris import scheduler
    P, rec = _project(tmp_path, [(30, 30, 20)])
    reg = tomojobs.tomo_registry()
    a = _real_denoise(P, rec)
    b = _real_denoise(P, rec)                       # the newest finished Denoise
    wj = P.new_job("TomoDewedge", dict(tomograms=rec.id), [rec], "dw")
    _write_copy(P, wj, np.zeros((40, 128, 128), np.float32))
    P.set_status(wj, "finished", dict(dewedged=1))
    # I1 (b): to the TomoReconstruct -> raw
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=a.id), dict(BLOB)).id)
    P.set_status(j, "queued")
    n = P.job(scheduler.change_inputs(P, j, {"tomograms": rec.name}).id)
    assert n.id != j.id and n.params["tomograms"] == rec.id and n.params["tomogram"] == "raw", n.params
    assert "tomogram_job" not in n.params and "tomograms_input" not in n.params and b.id not in n.inputs
    # ... and to a TomoDewedge job: its copies, no refusal
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=a.id), dict(BLOB)).id)
    P.set_status(j, "queued")
    n = P.job(scheduler.change_inputs(P, j, {"tomograms": wj.name}).id)
    assert n.params["tomogram"] == "wedge_filled" and n.params["tomogram_job"] == wj.id, n.params
    # M1: a failed or cancelled copy job is refused (queued / running: waited for)
    for st in ("failed", "cancelled"):
        bad = P.new_job("Denoise", dict(tomograms=rec.id), [rec], st)
        P.set_status(bad, st, dict(denoised=1))
        for typ, kw in (("TomoPick", dict(BLOB)), ("TomoHandPick", {})):
            with pytest.raises(ValueError, match=f"is {st}"):
                tomojobs.new_job(P, typ, dict(tomograms=bad.id), kw)
    q = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "queued")
    P.set_status(q, "queued")
    assert P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=q.id), dict(BLOB)).id).params["tomogram_job"] == q.id
    # M3: a mode that reads the reconstructed tomograms names them
    with pytest.raises(ValueError, match=f"mode learned reads the reconstructed tomograms; choose the TomoReconstruct "
                                         f"{rec.name}"):
        tomojobs.new_job(P, "TomoPick", dict(tomograms=a.id), dict(mode="learned", diameter_a=80.0, positives="1"))
    # M4 + M5: made with the setting (tomogram_job = B, the newest Denoise), changed in place to wedge_filled
    k = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=rec.id), dict(BLOB, tomogram="denoised")).id)
    assert k.params["tomogram_job"] == b.id
    P.set_status(k, "queued")
    k = scheduler.change_settings(P, k, dict(tomogram="wedge_filled"))
    t = tomoview.tomograms(P, k)["TS_p"]            # M5: tomogram_job (a Denoise job) is not the wedge-filled choice
    assert t["dewedge_job"] == wj.name, t
    k2 = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=rec.id), dict(BLOB, tomogram="denoised")).id)
    P.update_params(k2, tomogram_job=a.id)          # (a job whose copy job is the older one, then changed in place)
    P.set_status(k2, "queued")
    k2 = scheduler.change_settings(P, k2, dict(tomogram="wedge_filled"))
    k2 = P.job(scheduler.change_settings(P, k2, dict(tomogram="denoised")).id)
    assert tomoview.tomograms(P, k2)["TS_p"]["denoise_job"] == a.name       # the same kind again: its own copy
    P.update_params(k2, tomogram="wedge_filled")
    assert tomoview.tomograms(P, P.job(k2.id))["TS_p"]["denoise_job"] == b.name   # another kind: not a's (the newest)
    reg["TomoPick"].run(P, P.job(k.id))                                       # M4: the new copy job is an input
    k = P.job(k.id)
    assert k.params["tomogram_job"] == wj.id and wj.id in k.inputs
    assert k.name in P.dependents(wj), P.dependents(wj)
    # M2: a hand pick on a copy at another voxel size: the page and the summary say so
    c = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "coarse")
    _write_balls(P, c)                              # (binned 2x: 20 Å/voxel)
    P.set_status(c, "finished", dict(denoised=1))
    h = P.job(tomojobs.new_job(P, "TomoHandPick", dict(tomograms=c.id), {}).id)
    t = tomoview.tomograms(P, h)["TS_p"]
    assert "denoised" not in t and any("20 Å/voxel" in x and c.name in x for x in t["copy_notes"]), t
    assert any("20 Å/voxel" in x for x in tomoview.tomo_info(P, h, 0)["copy_notes"])
    assert h.status == "waiting" and any("showing the reconstructed tomogram" in w
                                         for w in P.summary_of(h).get("warnings") or []), P.summary_of(h)


def _dashboard_edit(c, h, job, inputs, settings, two_calls=False):
    """The form's Save of an edit with a new input (dash.js): one /api/project/edit with the inputs and every field's
    value (scheduler.edit_job); two_calls: /api/project/inputs, then /api/project/settings (the form before it, and
    still the routes for other callers)."""
    if not two_calls:
        r = c.post("/api/project/edit", json=dict(job=job.name, inputs=inputs, settings=settings), headers=h)
        assert r.status_code == 200, r.text
        return r.json()["job"]
    r = c.post("/api/project/inputs", json=dict(job=job.name, inputs=inputs), headers=h)
    assert r.status_code == 200, r.text
    name = r.json()["job"]
    r = c.post("/api/project/settings", json=dict(job=name, settings=settings), headers=h)
    assert r.status_code == 200, r.text
    return name


def test_dashboard_edit_of_the_input(tmp_path, monkeypatch):
    """The edit form's Save (one /api/project/edit; the old two calls for the user's own label) with the
    form's values (dash.js tomoCopyForm: "Pick in" shows the copy job's kind, raw once the input leaves a copy job)
    and a new threshold. A: Denoise A -> the TomoReconstruct: raw
    (not the newest Denoise B). B: Denoise A -> a TomoDewedge job: wedge_filled. C: the TomoReconstruct (raw) ->
    Denoise A: denoised. Each with the threshold, no error, the default label made again for the new input (a user's
    own label kept). The user may choose denoised on the TomoReconstruct: in the same edit, or in a later settings
    change after a change of inputs alone (api, MCP) - nothing of the old input is remembered."""
    import dataclasses
    from fastapi.testclient import TestClient
    from celeris import webapp
    from celeris.jobspec import settings_of
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    from celeris import scheduler as _sch          # the dashboard's queue starts nothing here (a queued TomoPick it
    monkeypatch.setattr(_sch, "next_job", lambda *a, **k: None)    # started could not be edited: a flaky refusal)
    P, rec = _project(tmp_path, [(30, 30, 20)])
    a = _real_denoise(P, rec)
    b = _real_denoise(P, rec)
    wj = P.new_job("TomoDewedge", dict(tomograms=rec.id), [rec], "dw")
    _write_copy(P, wj, np.zeros((40, 128, 128), np.float32))
    P.set_status(wj, "finished", dict(dewedged=1))
    c = TestClient(webapp.create(str(tmp_path / "wd"), P.root))
    h = {"X-Celeris-Project": P.root}

    def queued(inp, label="", **kw):
        j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=inp.id), dict(BLOB, **kw), label).id)
        P.set_status(j, "queued")
        return P.job(j.id)

    def form(j, **kw):                               # the form's values, as it sends them: a job field set to none is
        v = dataclasses.asdict(settings_of(j, tk.TomoPickSettings))     # 0 (surfaces: "" -> 0 was refused as "names
        v.update(kw, surfaces=0)                     # another job", so no TomoPick could be edited from the form)
        return {k: ("" if x is None else x) for k, x in v.items()}

    cases = [("A", a, rec, "raw", None), ("B", a, wj, "wedge_filled", wj), ("C", rec, a, "denoised", a)]
    for what, old_in, new_in, kind, copy in cases:
        j = queued(old_in)
        n = P.job(_dashboard_edit(c, h, j, {"tomograms": new_in.name}, form(j, threshold=0.42, tomogram=kind)))
        assert n.params["tomograms"] == rec.id and n.params["tomogram"] == kind, (what, n.params)
        assert n.params["threshold"] == 0.42, (what, n.params)
        assert n.params.get("tomogram_job") == (copy.id if copy else None), (what, n.params)
        assert b.id not in n.inputs, (what, n.inputs)
        assert n.label == "blob80" + {"raw": "", "denoised": "_dn", "wedge_filled": "_dw"}[kind], (what, n.label)
        if what == "A":                              # the edit is over: denoised may be chosen now
            m = P.job(scheduler_change(P, n, dict(tomogram="denoised")).id)
            assert m.params["tomogram"] == "denoised"
    # the TomoReconstruct and "Denoised copies" chosen in the same edit: denoised
    j = queued(a)
    n = P.job(_dashboard_edit(c, h, j, {"tomograms": rec.name}, form(j, tomogram="denoised")))
    assert n.params["tomograms"] == rec.id and n.params["tomogram"] == "denoised", n.params
    # a change of inputs alone (api, MCP: no settings call), then denoised chosen deliberately: stored as denoised
    from celeris import scheduler
    j = queued(a)
    n = P.job(scheduler.change_inputs(P, j, {"tomograms": rec.name}).id)
    assert n.params["tomogram"] == "raw"
    m = P.job(scheduler_change(P, n, dict(tomogram="denoised")).id)
    assert m.params["tomogram"] == "denoised", m.params
    # a user's own label stays
    j = queued(a, label="mine")
    n = P.job(_dashboard_edit(c, h, j, {"tomograms": rec.name}, form(j, tomogram="raw"), two_calls=True))
    assert n.label == "mine" and n.params["tomogram"] == "raw"


def scheduler_change(P, j, values):
    from celeris import scheduler
    return scheduler.change_settings(P, j, values)


def test_copy_notes_wording_and_pages(tmp_path):
    """A copy on another grid: the voxel size and the box when both differ, the box alone when only it does; said on
    pages of jobs that chose copies (a TomoPick set to them, the Denoise job itself), not on the TomoReconstruct's."""
    P, rec = _project(tmp_path, [(30, 30, 20)])
    raw = P.abs(tomoview.tomograms(P, rec)["TS_p"]["path"])
    d = P.new_job("Denoise", dict(tomograms=rec.id), [rec], "box")
    _write_copy(P, d, np.zeros((40, 100, 100), np.float32))       # same voxel, another box
    note = tomoview.other_grid_note(raw, os.path.join(d.data_path, "Tomograms", "TS_p.mrc"), d, "denoised")
    assert "100 x 100 x 40 voxels" in note and "128 x 128 x 40 voxels" in note and "Å/voxel" not in note, note
    _write_balls(P, d)                                              # 20 Å/voxel, 64 x 64 x 20
    note = tomoview.other_grid_note(raw, os.path.join(d.data_path, "Tomograms", "TS_p.mrc"), d, "denoised")
    assert "20 Å/voxel, 64 x 64 x 20 voxels" in note and "10 Å/voxel, 128 x 128 x 40 voxels" in note, note
    P.set_status(d, "finished", dict(denoised=1))
    assert "copy_notes" not in tomoview.tomograms(P, rec)["TS_p"]
    assert tomoview.tomograms(P, P.job(d.id))["TS_p"]["copy_notes"]
    j = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=d.id), dict(BLOB)).id)
    assert tomoview.tomograms(P, j)["TS_p"]["copy_notes"]
    r = P.job(tomojobs.new_job(P, "TomoPick", dict(tomograms=rec.id), dict(BLOB)).id)        # raw: no note
    assert "copy_notes" not in tomoview.tomograms(P, r)["TS_p"]


def test_membrane_segmentation_refuses_a_denoise_of_micrographs(tmp_path):
    """MembraneSegment takes a Denoise job of tomograms, never one of micrographs: the chooser, the graph's wire rule
    (input_refusal) and making the job agree (the graph offered the wire and making it raised)."""
    from celeris import jobgraph
    P, rec = _project(tmp_path, [(30, 30, 20)])
    tomojobs.ensure_types()
    reg = {**tomojobs.tomo_registry(), **jobgraph._reg()}
    mics = P.new_job("Denoise", dict(micrographs=rec.id), [rec], "mics")
    P.set_status(mics, "finished", dict(denoised=1))
    sp = reg["MembraneSegment"]
    i = next(x for x in sp.inputs if x.name == "tomograms")
    assert jobinputs.input_refusal(P, sp, i, P.job(mics.id), reg) is not None
    assert mics.name not in [c["name"] for c in jobinputs.candidates(P, "MembraneSegment", "tomograms")]
