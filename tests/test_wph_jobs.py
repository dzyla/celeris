# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The VolumeTools and ModelValidate jobs on a small project (a Refine3D job holding a synthetic map and half maps, a
LocalRefine job with a sharper domain and its mask): every operation writes a map job that the next job reads
(map.mrc, map_nomask.mrc, half maps), with its numbers in the summary. ~20 s.

    pytest -q tests/test_wph_jobs.py
"""
import math

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import modelval as mv
from celeris import voltools as vt

B, APIX = 48, 2.0


@pytest.fixture(scope="module")
def prj(tmp_path_factory):
    from celeris import project as pr
    for t in ("VolumeTools", "ModelValidate"):     # until project.JOB_TYPES lists them
        if t not in pr.JOB_TYPES:
            pr.JOB_TYPES = pr.JOB_TYPES + (t,)
    p = pr.Project(str(tmp_path_factory.mktemp("wph") / "prj"))
    rng = np.random.default_rng(0)
    atoms = rng.uniform(-11, 11, (300, 3))
    atoms = atoms[np.linalg.norm(atoms, axis=1) < 11] + B * APIX / 2
    n = len(atoms)
    model = mv.Model(xyz=atoms, element=np.array(["C"] * n), b=np.full(n, 30.0, np.float32), occ=np.ones(n, np.float32),
                     name=np.array(["CA"] * n), resname=np.array(["ALA"] * n), chain=np.array(["A"] * n),
                     resseq=np.arange(1, n + 1).astype(str), het=np.zeros(n, bool))
    mv.write_pdb(p.abs("model.pdb"), model)
    truth = mv.model_map(model, B, APIX, b_add=60.0, dev="cpu")
    truth = truth / truth.std()
    g = torch.Generator().manual_seed(1)
    h1, h2 = (truth + 0.3 * torch.randn(truth.shape, generator=g) for _ in range(2))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, v in (("map.mrc", 0.5 * (h1 + h2)), ("map_nomask.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1),
                  ("half2_unfil.mrc", h2)):
        ab._save_mrc(rj.out(nm), v, APIX)
    p.set_status(rj, "finished", dict(resolution_a=5.0))
    c = torch.arange(B, dtype=torch.float32) - B // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    mask = 0.5 + 0.5 * torch.cos(math.pi * ((torch.sqrt((x - 4) ** 2 + y ** 2 + z ** 2) - 6) / 3).clamp(0, 1))
    lj = p.new_job("LocalRefine", dict(), [rj], "focus")
    for nm, v in (("map.mrc", truth), ("map_nomask.mrc", truth), ("half1_unfil.mrc", truth), ("half2_unfil.mrc", truth),
                  ("mask.mrc", mask)):
        ab._save_mrc(lj.out(nm), v, APIX)
    p.set_status(lj, "finished", dict(resolution_a=4.0))
    return dict(p=p, rj=rj, lj=lj, truth=truth, mask=mask)


def _read(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return torch.as_tensor(np.array(f.data, np.float32)), float(f.voxel_size.x)


def test_volume_tools_operations(prj):
    p, rj, lj = prj["p"], prj["rj"], prj["lj"]
    S = vt.VolumeToolsSettings
    # flip, then flip the flipped job again: back to the original
    j1 = vt.volume_tools_job(p, rj, None, S(operation="flip_hand"))
    s1 = vt.run_volume_tools(p, j1, log=lambda *a: None)
    j2 = vt.volume_tools_job(p, j1, None, S(operation="flip_hand"))
    vt.run_volume_tools(p, j2, log=lambda *a: None)
    v0, _ = _read(rj.find("map_nomask.mrc"))
    v2, _ = _read(j2.find("map_nomask.mrc"))
    assert torch.allclose(v0, v2) and s1["half_maps"] and j1.find("half2_unfil.mrc") and j1.find("map_views.png")
    # resample to a finer pixel and a bigger box: the half-map FSC (same shells) kept
    j3 = vt.volume_tools_job(p, rj, None, S(operation="resample", apix=1.5, box=72))
    s3 = vt.run_volume_tools(p, j3, log=lambda *a: None)
    v3, ap3 = _read(j3.find("map.mrc"))
    assert v3.shape[0] == 72 and abs(ap3 - 1.5) < 1e-4 and s3["apix"] == 1.5
    # align the flipped map back onto the original (local search is enough: same orientation, other hand only)
    j4 = vt.volume_tools_job(p, j1, rj, S(operation="align", check_hand=True))
    s4 = vt.run_volume_tools(p, j4, log=lambda *a: None)
    assert s4["hand_flipped"] and s4["rotation_deg"] < 1.0, s4
    assert j4.find("fsc.png") and j4.find("half1_unfil.mrc")
    # composite: the consensus with the focused map in its mask
    j5 = vt.volume_tools_job(p, rj, None, S(operation="composite", locals=(lj.id,)))
    s5 = vt.run_volume_tools(p, j5, log=lambda *a: None)
    v5, _ = _read(j5.find("map.mrc"))
    m = prj["mask"] >= 1 - 1e-6
    d5 = float((v5[m] - prj["truth"][m] * s5["scales"][0]).abs().max() / prj["truth"][m].abs().max())
    assert d5 < 2e-3, d5                     # the focused map alone inside its mask (scale rounded in the summary)
    assert abs(s5["scales"][0] - 1) < 0.1 and j5.find("composite_weights.mrc") and j5.find("half2_unfil.mrc")
    with pytest.raises(ValueError):
        vt.volume_tools_job(p, rj, None, S(operation="resample"))


def test_model_validate_job(prj):
    p, rj = prj["p"], prj["rj"]
    j = mv.model_validate_job(p, rj, mv.ModelValidateSettings(model="model.pdb"))
    s = mv.run_model_validate(p, j, log=lambda *a: None)
    assert s["atoms_in_box"] == 1.0 and s["cc_mask"] > 0.8, s
    assert s["map_model_masked_0.5_a"] < 8.0, s
    # not refined against one half map: FSC work - free is not tested
    assert s["work_free_test"] == "not tested" and "work_minus_free_mean" not in s, s
    assert j.find("model_fsc.png") and j.find("residues.csv") and j.find("map_from_model.mrc") and j.find("qscore.png")
    assert "FSC 0.5" in mv.key(s)
    assert not any("use_sharpened" in w for w in s["warnings"])
    # use_sharpened on a job without a sharpened map: the unsharpened map, said in the warnings (was silent)
    js = mv.model_validate_job(p, rj, mv.ModelValidateSettings(model="model.pdb", use_sharpened=True))
    ss = mv.run_model_validate(p, js, log=lambda *a: None)
    assert any("no sharpened map" in w for w in ss["warnings"]) and ss["cc_mask"] == pytest.approx(s["cc_mask"])
    # a map whose origin is not 0 (an EMDB entry, a cut-out): the model in that frame scores the same and the model
    # map written keeps the origin, so it overlays the input map
    from celeris.maputil import read_mrc, write_mrc
    o = (6.0, -3.0, 2.5)
    vol, apix = read_mrc(rj.find("map.mrc"))
    write_mrc(p.abs("map_origin.mrc"), vol, apix, origin_a=o)
    assert np.allclose(mv._origin(p.abs("map_origin.mrc"), apix), o)
    m = mv.read_model(p.abs("model.pdb"))
    from dataclasses import replace
    mv.write_pdb(p.abs("model_o.pdb"), replace(m, xyz=m.xyz + np.array(o)))     # (a read model also carries n_models)
    write_mrc(p.abs("map_zero.mrc"), vol, apix)
    from celeris import importmap
    from celeris.importmap import ImportMapSettings, import_map_job
    out = {}
    for name, model in (("map_origin.mrc", "model_o.pdb"), ("map_zero.mrc", "model.pdb")):
        ij = import_map_job(p, ImportMapSettings(path=p.abs(name)))
        importmap.run_import_map(p, ij, log=lambda *a: None)
        jv = mv.model_validate_job(p, ij, mv.ModelValidateSettings(model=model, q_scores=False, geometry=False))
        out[name] = (mv.run_model_validate(p, jv, log=lambda *a: None), jv)
    (s2, j2), (s0, _) = out["map_origin.mrc"], out["map_zero.mrc"]
    assert np.allclose(s2["origin_a"], o) and abs(s2["cc_mask"] - s0["cc_mask"]) < 1e-3, (s2, s0)
    assert np.allclose(mv._origin(mv.model_map_file(j2), apix), o)
