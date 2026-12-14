# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every consumer of a TomoPick job takes a TomoHandPick job too (tomo_pick.PICK_JOB_TYPES), the picks table keeps
TomoHandPick's extra columns (and their dtypes) through a rethreshold, and a hand-placed point is cut out centred."""
import os
import re

import numpy as np
import pytest

from celeris import jobs
from celeris import tomo_extract as te
from celeris import tomo_pick as tk
from celeris import tomohandpick as th
from celeris import tomojobs
from celeris.tomo_io import TiltSeriesSet

from test_tomohandpick import APIX, Z0, project  # noqa: F401  (the fixture: a reconstructed simulated series)


def test_every_input_taking_tomopick_takes_handpick():
    tomojobs.ensure_types()
    for spec in jobs.registry().values():
        for i in spec.inputs:
            if "TomoPick" in (i.types or ()):
                assert "TomoHandPick" in i.types, (spec.type, i.name)


# files where a literal "TomoPick" is about the job type itself (its own registry entry, citations, docs, GPU
# scheduling, its own modes), not a list of types that supply picks
ALLOW = {
    "pickjobs.py": "the definition of PICK_JOB_TYPES",
    "tomo_pick.py": "the TomoPick job's own code (PICK_JOB_TYPES, its modes, rethreshold's new TomoPick job)",
    "citations.py": "the references of the TomoPick job and its modes",
    "mdpage.py": "guide anchors per job type",
    "jobguide.py": "the per-job-type guide text (a key per job type, not a list of pick types)",
    "wiki.py": "wiki pages per job type",
    "uimeta.py": "the TomoPick form",
    "jobpresets.py": "built-in presets of the TomoPick job",
    "scheduler.py": "TOMO_SHARED: types that run on a GPU (TomoHandPick uses none)",
    "tomohandpick.py": "its candidate types (tomo_pick.PICK_JOB_TYPES)",
    "project.py": "job types holding sets of tomograms' picks listed by the catalog (type of its own)",
    "tomojobs.py": "the TomoPick registry entry and the type list",
    "tomo_refine.py": "helical_of: the filament width of a TomoPick (template_picks moved to tomo_refine_set.py)",
    "tomo_refine_set.py": "template_picks: the poses of a TomoPick in template mode only (moved from tomo_refine.py)",
    "placemol.py": "the template of a TomoPick job",
    "validation.py": "the poses of a TomoPick job by its mode",
    "tomo_class2d.py": "the diameter of a TomoPick job",
    "tomoview.py": "per-type page logic and the threshold of a TomoPick job",
    "jobinputs.py": "SUGGEST: the next steps after a job of this type",
    "jobinputs_core.py": "per-type keys: STATE_CHECKS (a TomoPick's tomograms input) and REFERENCE_SETTINGS (moved from "
                         "jobinputs.py)",
    "jobworkflows.py": "a workflow's TomoPick step",
    "e2e.py": "stage and output tables per job type",
    "jobreport.py": "the picks section of a job holding picks",
    "tomo_extract.py": "regroup: spheres of a TomoPick only",
    "learn.py": "the STA tutorial's lesson step for its own TomoPick job (not a list of pick sources)",
    "livesta.py": "the job type each Live STA stage makes (its own TomoPick, not a list of pick sources)",
    "pickthreshold.py": "pickers with a score threshold to move (TomoHandPick's picks have no score)",
    "tomo_io_star.py": "CTF_ANGLE_READERS: job types that read astigmatism angles (TomoPick's template CTF; "
                       "TomoHandPick reads none; moved from tomo_io.py)",
}


def test_no_literal_tomopick_type_lists():
    root = os.path.join(os.path.dirname(__file__), "..", "celeris")
    bad = []
    for f in sorted(os.listdir(root)):
        if not f.endswith(".py") or f in ALLOW:
            continue
        for n, line in enumerate(open(os.path.join(root, f), encoding="utf-8"), 1):
            if re.search(r"""["']TomoPick["']""", line):
                bad.append(f"{f}:{n}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_rethreshold_keeps_extra_columns(project):
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[-240.0, -160.0, Z0]], dir=[[0, 0, 100]]))
    th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    assert str(np.asarray(t["review"]).dtype) == "int8" and str(np.asarray(t["model"]).dtype) == "int32"
    new = tk.rethreshold(P, j, 0.0)
    u = tk.load_picks(P, new, keep_only=False)[0]
    assert set(th.EXTRA) <= set(u)
    for c, dt in (("model", "int32"), ("model_kind", "int8"), ("review", "int8")):
        assert str(np.asarray(u[c]).dtype) == dt, c
        assert np.array_equal(np.asarray(u[c]), np.asarray(t[c]))
    # nothing kept in any series: an empty table with the same dtypes
    tk.save_picks(P, P.job(new.id), TiltSeriesSet.load(P, new), {}, extra=th.EXTRA)
    z = P.table(P.job(new.id), "picks").read()
    for c, dt in (("model", "int32"), ("model_kind", "int8"), ("review", "int8")):
        assert str(np.asarray(z[c]).dtype) == dt, c


def test_hand_point_extracts_centred(project):
    P, _, j2 = project
    # the simulated ball at voxel (x, y, z) = (40, 40, 20): (-240, -160, Z0) Å in the tomogram's frame
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[-240.0, -160.0, Z0]], dir=[[0, 0, 100]]))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[260.0, 140.0, Z0]], dir=[[0, 0, 100]]))   # the other ball
    th.confirm(P, j)
    reg = tomojobs.tomo_registry()
    plain = dict(bin=1.0, box=32, crop=32, max_dose=200.0, premultiply_ctf=False, invert=False, circle_crop=False,
                 dtype="float32")
    ex = tomojobs.new_job(P, "TomoExtract", dict(picks=j.id), plain)
    s = reg["TomoExtract"].run(P, ex)
    assert s["particles"] == 2
    tp = te.TomoParticles.load(P, ex)
    fr = tp.frames(0)
    ts = TiltSeriesSet.load(P, ex)
    rows = ts.geometry(0)[0]
    deg = np.asarray(ts.column("tilt_deg"))[rows][np.asarray(tp.tilts["row"])[fr].astype(int)]
    imgs = tp.images(0)
    k = int(np.argmin(np.abs(deg)))                                                 # the 0 deg tilt
    im = imgs[k]
    g = np.clip(-(im - np.median(im))[8:24, 8:24], 0, None)                        # the ball is dark (-projection)
    yy, xx = np.mgrid[8:24, 8:24]
    cx, cy = (g * xx).sum() / g.sum(), (g * yy).sum() / g.sum()
    assert abs(cx - 16) < 1.0 and abs(cy - 16) < 1.0, (cx, cy, deg[k])
    ex3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j.id), dict(bin=1.0, box=32, crop=32, max_dose=0.0))
    reg["TomoExtract"].run(P, ex3)                                    # (the 3D jobs take CTF-premultiplied stacks)
    rp = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=ex3.id), dict(sym="C1", diameter_a=150.0))
    out = reg["TomoReconstructParticle"].run(P, rp)
    assert out


def test_light_modules_stay_torch_free():
    import subprocess
    import sys
    root = os.path.join(os.path.dirname(__file__), "..")
    for mod in ("e2e", "pickjobs", "placemol", "tomo_class2d", "tomoview"):  # (subvol_job loads torch anyway)
        r = subprocess.run([sys.executable, "-c", f"import celeris.{mod}, sys; print('torch' in sys.modules)"],
                           cwd=root, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=root))
        assert r.returncode == 0, (mod, r.stderr[-300:])
        assert r.stdout.strip() == "False", mod
