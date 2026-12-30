# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Find unexplained density (celeris/unexplained.py): half maps made from a model of residues about a pocket and a
ring ligand. With the ligand left out of the model, the first reproducible blob is the ligand (class "ligand", near
the pocket's residues); with the model explaining the map (noise only in the difference) nothing is reproducible,
over several noise seeds; a larger piece left out (a cluster of residues) is "large" or "other" with a mass near its
own. The job's files, its summary key and its job-report section. CPU only, seconds."""
import json
import os

import numpy as np
import pytest
import torch

from celeris import modelval as mv
from celeris import unexplained as ux

from test_ligandreport import APIX, N, ORIGIN, _maps, _model, _write   # noqa: E402  (the same synthetic pocket)

CPU = torch.device("cpu")


def _run(model, h1, h2, **kw):
    s = ux.UnexplainedSettings(**kw)
    return ux.analyse(None, h1, h2, model, APIX, ORIGIN, 3.0, None, None, s, dev=CPU, log=lambda *a: None)


def test_left_out_ligand_is_found_first():
    truth = _model()
    h1, h2 = _maps(truth, seed=3)
    r = _run(_model(with_ligand=False), h1, h2)
    rep = [b for b in r["blobs"] if b["rank"] is not None]
    assert rep, "the ligand left out of the model is not found"
    b = rep[0]
    lig = truth.xyz[truth.resname == "LIG"].mean(0)
    assert np.linalg.norm(np.array(b["centroid"]) - lig) < 2.0
    assert b["class"] == "ligand" and b["reproducible"] and b["cv_z1"] >= 3 and b["cv_z2"] >= 3
    assert b["residues"] and all(x.startswith("A:ALA:") for x in b["residues"])
    assert 50 < b["volume_a3"] < 1500
    # the label map holds the blob's voxels under its number
    assert (r["labels"] == b["id"]).sum() * APIX ** 3 == pytest.approx(b["volume_a3"], rel=1e-3)


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_noise_only_is_not_reproducible(seed):
    truth = _model()
    h1, h2 = _maps(truth, seed=seed)
    r = _run(truth, h1, h2)
    assert not [b for b in r["blobs"] if b["rank"] is not None]
    assert abs(r["stats"]["scale_r2"]) <= 1.0


def test_left_out_residues_are_a_large_piece():
    truth = _model()
    rr = truth.resseq.astype(int)
    ca = truth.xyz[truth.name == "CA"]
    # the residues nearest one direction: a cluster at the pocket's edge, left out of the model
    d = ca @ np.array([1.0, 0.0, 0.0])
    gone = np.argsort(-d)[:12] + 1
    keep = ~np.isin(rr, gone) | (truth.resname == "LIG")
    h1, h2 = _maps(truth, seed=4)
    r = _run(mv.subset(truth, keep), h1, h2, large_kda=0.8)
    rep = [b for b in r["blobs"] if b["rank"] is not None]
    piece = truth.xyz[~keep]
    # the left-out atoms lie in reproducible blobs (labels at their voxels or a neighbour's), those blobs hold about
    # the piece's mass, and no reproducible blob lies away from the piece
    ids = {b["id"] for b in rep}
    v = np.round((piece - ORIGIN) / APIX).astype(int)
    lab = r["labels"]
    hit = [any(lab[z + dz, y + dy, x + dx] in ids for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
           for x, y, z in v]
    assert np.mean(hit) >= 0.7
    for b in rep:
        assert np.linalg.norm(piece - np.array(b["centroid"]), axis=1).min() < 4.0
    mass = (~keep).sum() / 5 * 71.0 / 1000                      # alanines, kDa
    # (the integrated difference: the volume at protein density undercounts loose residues, packed ones read right)
    assert 0.5 * mass < sum(b["mass_kda"] for b in rep) < 1.5 * mass
    assert all(b["class"] not in ux.FLAGGED for b in rep)


def test_job_files_and_report(tmp_path):
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    h1, h2 = _maps(_model(), seed=3)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    mv.write_cif(os.path.join(p.root, "model.cif"), _model(with_ligand=False))
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j = jobs.new_job(p, "UnexplainedDensity", {"map": im.id}, dict(model="model.cif"))
    s = jobs.registry()["UnexplainedDensity"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert s["reproducible"] >= 1 and s["table"][0]["class"] == "ligand"
    assert "reproducible blob" in ux.key(s)
    for f in ("difference.mrc", "difference_z.mrc", "blob_labels.mrc", "blob_mask.mrc", "blobs.csv", "blobs.json",
              "blobs.cmm", "unexplained.cxc", "model_trace.json"):
        assert j.find(f), f
    d = json.load(open(j.find("blobs.json"), encoding="utf-8"))
    assert d["blobs"][0]["rank"] == 1 and d["stats"]["difference_of"] == "half maps' mean"
    cxc = open(j.find("unexplained.cxc"), encoding="utf-8").read()
    assert "color zone" in cxc and "blobs.cmm" in cxc
    from celeris.maputil import read_mrc
    lab, ap = read_mrc(j.find("blob_labels.mrc"))
    assert lab.max() == len(d["blobs"]) and ap == pytest.approx(APIX)
    from celeris.jobreport import build
    rep = build(p, j.id, {})
    secs = {x.get("key") for x in rep.get("sections", [])}
    assert "unexplained" in secs


def test_model_mask_without_a_soft_edge_ends_at_its_radius():
    """model_mask(radius, soft 0) is 0 beyond the radius at every pixel size: voxels outside the search cube had a
    squared distance of the largest offset + 1, which at 0.9 A / px and 8 A read 7.999 A - inside - and made the whole
    box the mask (unexplained.analyse's solvent, > 8 A from the model, was empty; 25 of 201 pixel sizes 0.5 - 2.5 A)."""
    import numpy as np
    import torch
    from celeris import modelval as mv
    m = mv.Model(xyz=np.array([[40.0, 40.0, 40.0]]), element=np.array(["C"]), b=np.array([20.0]), occ=np.ones(1),
                 name=np.array(["CA"]), resname=np.array(["ALA"]), chain=np.array(["A"]), resseq=np.array(["1"]),
                 het=np.zeros(1, bool))
    for apix in (0.82, 0.9, 1.0, 1.07):
        n = int(80 / apix)
        mk = mv.model_mask(m, n, apix, (0.0, 0.0, 0.0), 8.0, 0.0, dev=torch.device("cpu"))
        share = float((mk > 0.5).float().mean())
        want = 4 / 3 * np.pi * 8.0 ** 3 / (n * apix) ** 3
        assert abs(share - want) < 0.3 * want, (apix, share, want)


def test_go_to_blob_lands_in_a_curved_blob():
    """Go to blob centres on site_vox, a point in the blob: the D-weighted centroid of a C-shaped blob (a missing
    two-domain piece, a crescent beside a side chain) lies in its hollow, where the map has nothing (the editor's first
    three blobs on a 2.6 A map: centroids at -3.8 to 2.3 rms in the map, 18 A from any atom). site_vox in the map's
    voxels (x, y, z; the frame the page's trace and centreAt use) is a voxel of the blob; a compact blob keeps its
    centroid. The editor's op sends it (modelzone.DIFF_KEYS)."""
    from celeris import modelzone as mz
    n, apix, origin = 48, 1.25, np.array([-20.0, 10.0, 5.0])
    zz, yy, xx = np.mgrid[:n, :n, :n].astype(np.float64)
    r = np.hypot(xx - 24, yy - 24)
    ang = np.degrees(np.arctan2(yy - 24, xx - 24)) % 360
    arc = (np.hypot(r - 9, zz - 24) <= 2.2) & (ang >= 40) & (ang <= 320)          # a C: 280 degrees of a ring
    ball = np.hypot(np.hypot(xx - 24, yy - 9), zz - 10) <= 3.0                     # and a compact blob
    D = np.where(arc | ball, 1.0, 0.0).astype(np.float32)
    z = (10.0 * D).astype(np.float32)
    m = mv.Model(xyz=np.array([[2.0, 2.0, 2.0]]) * apix + origin, element=np.array(["C"]), b=np.array([20.0]),
                 occ=np.ones(1), name=np.array(["CA"]), resname=np.array(["ALA"]), chain=np.array(["A"]),
                 resseq=np.array(["1"]), het=np.zeros(1, bool))
    blobs, lab = ux.find_blobs(z, D, D, np.ones_like(D), None, m, apix, origin, ux.UnexplainedSettings(), 0.1, 1.0,
                               0.2, log=lambda *a: None)
    assert len(blobs) == 2
    at = lambda v: lab[tuple(np.round(v).astype(int)[::-1])]                     # noqa: E731  (x y z voxels)
    c = next(b for b in blobs if at(b["centroid_vox"]) == 0)                      # the C: its centroid is in the hollow
    k = next(b for b in blobs if b is not c)
    assert at(c["site_vox"]) == c["id"] and at(k["site_vox"]) == k["id"]
    assert k["site_vox"] == k["centroid_vox"]
    vox = np.argwhere(lab == c["id"])[:, ::-1]                                     # the blob's nearest voxel to it
    d = np.linalg.norm(vox - np.array(c["centroid_vox"]), axis=1)
    assert np.linalg.norm(np.array(c["site_vox"]) - c["centroid_vox"]) == pytest.approx(d.min(), abs=0.01)
    # in A (the model's frame) the site is the blob's voxel: x = origin + voxel x apix
    v = np.round((np.array(c["site_vox"]) * apix + origin - origin) / apix).astype(int)
    assert arc[v[2], v[1], v[0]]
    assert {"site_vox", "axes_a"} <= set(mz.DIFF_KEYS)


def test_full_map_without_halves_reports_untested_blobs_not_reproducible(tmp_path):
    """Without half maps a blob is untested (reproducible None) but the summary counted every ranked blob
    as reproducible ("in both half maps"), and the job report titled them so."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    h1, h2 = _maps(_model(), seed=3)
    _write(os.path.join(p.root, "map.mrc"), (h1 + h2) / 2)
    mv.write_cif(os.path.join(p.root, "model.cif"), _model(with_ligand=False))
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j = jobs.new_job(p, "UnexplainedDensity", {"map": im.id}, dict(model="model.cif"))
    s = jobs.registry()["UnexplainedDensity"].run(p, j, log=lambda *a: None)
    d = json.load(open(p.job(j.id).find("blobs.json"), encoding="utf-8"))
    ranked = [b for b in d["blobs"] if b["rank"] is not None]
    assert ranked and all(b["reproducible"] is None for b in ranked)
    assert s["reproducible"] == 0 and s["untested"] == len(ranked), s
    assert "untested" in ux.key(s) and "reproducible" not in ux.key(s)
    sec = ux.report_section(p, p.job(j.id), s)
    titles = [b.get("title") for b in sec["blocks"]] if "blocks" in sec else [str(sec)]
    assert not any("Reproducible" in str(t) for t in titles) and "not tested" in str(sec)
    # the mask holds the reproducible blobs: none here (every blob is in blob_labels.mrc)
    import mrcfile
    with mrcfile.open(p.job(j.id).find("blob_mask.mrc"), permissive=True) as m:
        assert int(np.asarray(m.data).sum()) == 0
    # a summary written before the untested count (the earlier rule: every ranked blob as "reproducible") reads as untested
    old = {k: v for k, v in s.items() if k != "untested"}
    old["reproducible"] = len(ranked)
    old["stats"] = {k: v for k, v in s["stats"].items() if k != "half_test"}
    assert "untested" in ux.key(old) and "reproducible" not in ux.key(old)


def test_a_model_job_and_a_model_file_together_are_refused(tmp_path):
    """model_job and a model file were both accepted; the run measured the job's model (pairs[0]) and
    left the file - an edited model - unused without a word."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    _write(os.path.join(p.root, "map.mrc"), np.zeros((N, N, N), np.float32))
    mv.write_cif(os.path.join(p.root, "edited.cif"), _model())
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    fit = p.new_job("FitModel", dict(map=im.id, model="start.cif"), [p.job(im.id)], "fit")
    mv.write_cif(fit.out("fitted.cif"), _model(with_ligand=False))
    p.set_status(fit, "finished", dict(hand_flipped=False, cc=0.9))
    with pytest.raises(ValueError, match="not both"):
        jobs.new_job(p, "UnexplainedDensity", {"model_job": fit.id, "map": im.id}, dict(model="edited.cif"))
    # a job that names both (made before the refusal, or edited while queued) is refused when it runs
    j = jobs.new_job(p, "UnexplainedDensity", {"model_job": fit.id, "map": im.id}, {})
    p.set_params(j, model="edited.cif")
    with pytest.raises(ValueError, match="not both"):
        jobs.registry()["UnexplainedDensity"].run(p, p.job(j.id), log=lambda *a: None)


def test_a_blob_neither_half_found_is_not_reproducible_at_cv_z_zero():
    """With cv_z 0 a full-map blob with no overlapping half-map blob read cv 0 on both sides and passed
    (0 >= 0): reproducible without either half finding it."""
    truth = _model()
    h1, h2 = _maps(truth, seed=3)
    r = _run(_model(with_ligand=False), h1, h2, cv_z=0.0, half_threshold=1e4, half_peak=1e4)   # (no half-map blobs)
    assert r["blobs"], "the left-out ligand is a blob of the full map"
    assert not any(b["reproducible"] for b in r["blobs"]), [(b["cv_z1"], b["cv_z2"]) for b in r["blobs"]]


def test_the_listing_cap_is_said(tmp_path):
    """max_blobs cut the candidates before the half-map test and the classes without a word, so a
    confirmed blob below the cap was missing from the counts."""
    from celeris import jobs
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    truth = _model()
    h1, h2 = _maps(truth, seed=4)
    for name, v in (("map.mrc", (h1 + h2) / 2), ("h1.mrc", h1), ("h2.mrc", h2)):
        _write(os.path.join(p.root, name), v)
    # two pieces left out: the ligand and the residues farthest along -x (the other side of the pocket)
    rr = truth.resseq.astype(int)
    gone = np.argsort(truth.xyz[truth.name == "CA"] @ np.array([1.0, 0.0, 0.0]))[:6] + 1
    keep = ~np.isin(rr, gone) & (truth.resname != "LIG")
    mv.write_cif(os.path.join(p.root, "model.cif"), mv.subset(truth, keep))
    im = jobs.new_job(p, "ImportMap", {}, dict(path="map.mrc", half1="h1.mrc", half2="h2.mrc", resolution_a=3.0))
    jobs.registry()["ImportMap"].run(p, im, log=lambda *a: None)
    j = jobs.new_job(p, "UnexplainedDensity", {"map": im.id}, dict(model="model.cif", max_blobs=1))
    s = jobs.registry()["UnexplainedDensity"].run(p, j, log=lambda *a: None)
    assert s["stats"]["blob_candidates"] > 1 and s["blobs"] == 1, s["stats"]
    assert any("max_blobs" in w for w in s["warnings"]), s["warnings"]


def test_halves_tested_without_their_mean_as_the_difference(tmp_path):
    """use_halves off differences the full map and still tests the halves; the editor's summary read
    difference_of "map" as no half maps."""
    from types import SimpleNamespace
    from celeris.exemplarjobs import _blobs
    truth = _model()
    h1, h2 = _maps(truth, seed=3)
    s = ux.UnexplainedSettings(use_halves=False)

    def editor(r):
        path = str(tmp_path / "blobs.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(stats=r["stats"], blobs=r["blobs"]), f,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        nj = SimpleNamespace(name="u", find=lambda n: path if n == "blobs.json" else None)
        return _blobs(None, nj, SimpleNamespace(origin=(0.0, 0.0, 0.0), apix=APIX))

    r = ux.analyse((h1 + h2) / 2, h1, h2, _model(with_ligand=False), APIX, ORIGIN, 3.0, None, None, s, dev=CPU,
                   log=lambda *a: None)
    assert r["stats"]["difference_of"] == "map" and any(b["cv_z1"] is not None for b in r["blobs"])
    assert editor(r)["halves"] is True
    r = ux.analyse((h1 + h2) / 2, None, None, _model(with_ligand=False), APIX, ORIGIN, 3.0, None, None, s, dev=CPU,
                   log=lambda *a: None)
    assert editor(r)["halves"] is False


def test_blob_peaks_are_those_of_a_search_over_the_whole_box():
    """The blobs' peak z and peak difference are taken over the labelled voxels only (the whole-box search sorted
    every voxel, most of a job's time on a large map): the labels and the blobs kept are the same."""
    from scipy import ndimage
    rng = np.random.default_rng(1)
    z = ndimage.gaussian_filter(rng.normal(size=(48, 48, 48)).astype(np.float32), 1.5)
    z /= z.std()
    D = (0.3 * z + 0.05 * rng.normal(size=z.shape)).astype(np.float32)
    for low, peak, lev, peak_lev, min_vox in ((2.0, 2.5, 0.1, 0.2, 1), (1.5, 3.0, 0.3, 0.6, 4), (9.0, 9.0, 5.0, 5.0, 1)):
        lab, ok = ux._components(z, D, low, peak, lev, peak_lev, min_vox)
        ref, nl = ndimage.label((z > low) & (D >= lev))
        assert np.array_equal(lab, ref)
        want = [i for i in range(1, nl + 1) if z[ref == i].max() >= peak and D[ref == i].max() >= peak_lev
                and (ref == i).sum() >= min_vox]
        assert list(ok) == want
    assert len(ux._components(z, D, 2.0, 2.5, 0.1, 0.2, 1)[1]) > 5
