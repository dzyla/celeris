# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Maps from any job, and the ImportMap job (jobinputs.HOLDS / map_paths, voltools.job_maps, importmap.py). CPU, ~30 s.

    - every input of kind map accepts every job type that holds a map (no hand lists): registry-wide, so a new map
      maker is accepted everywhere at once; inputs needing half maps (Sharpen, DensityModify) take the types holding
      them; the exceptions are named here;
    - one loader for every map-holding type: a synthetic project with a job of each (the test fails when a new type
      holds a map and has no job here), each file filled with its own value, so the file read is known: the map before
      masking where there is one, a class map for "job:class" (the largest class by default), half maps where there
      are (a Sharpen job's: its refinement's), the masked map first for the viewer;
    - map_to_box reaches another pixel size exactly (an off-centre blob lands where it should);
    - ImportMap from a synthetic .mrc: with half maps on another grid (resampled), a mask, the resolution from the
      half maps' FSC; without them (another pixel size than the header's: written; linked when unchanged); a non-cubic
      map padded; what it holds decides the candidates (Sharpen, mask inputs) and new_job's checks; MaskCreate,
      VolumeTools, Sharpen and DensityModify run on it.

    pytest -q tests/test_map_inputs.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobinputs as ji
from celeris import jobs, jobspec, voltools
from celeris.project import Project

B, APIX = 24, 2.0
# map inputs that genuinely take less than every map job: the focused maps of a composite (they need their masks)
EXACT_MAP_INPUTS = {("VolumeTools", "locals")}


def _fill(job, name, value, box=B, apix=APIX):
    ab._save_mrc(job.out(name), torch.full((box,) * 3, float(value)), apix)


def _blobs(b, pts, sig=1.6):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p in pts:
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * sig * sig))
    return v


def _object(b, rad, n=30, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-rad, rad, 3)
        if np.linalg.norm(p) < rad:
            pts.append(tuple(p))
    return _blobs(b, pts)


def test_every_map_input_takes_every_map_job():
    reg = ji._reg()
    held = {t: set(ji.type_holds(t, reg)) for t in reg}
    maps = {t for t, h in held.items() if "map" in h}
    assert {"DensityModify", "ImportMap", "Sharpen", "VolumeTools", "MultiBody", "TemplateMatch", "InitialModel",
            "Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "ModeMaps", "ModelMap"} <= maps, maps
    seen = 0
    for t, sp in reg.items():
        for i in sp.inputs:
            if i.kind != "map":
                continue
            seen += 1
            if (t, i.name) in EXACT_MAP_INPUTS:
                continue
            assert not i.exact, f"{t}.{i.name}: an exact map input (name it in EXACT_MAP_INPUTS with the reason)"
            want = {x for x in maps if set(i.require) <= held[x]} - set(i.exclude)
            assert want <= set(i.types), (t, i.name, sorted(want - set(i.types)))
    assert seen >= 12
    for t in ("Sharpen", "DensityModify"):
        i = reg[t].inputs[0]
        assert "halves" in i.require and "ImportMap" in i.types and "DensityModify" not in i.types, (t, i)
    for t, n in (("Subtract", "mask"), ("LocalRefine", "mask"), ("Modes3D", "mask")):
        assert "ImportMap" in next(i for i in reg[t].inputs if i.name == n).types
    for t, n in (("Refine3D", "reference"), ("Class3D", "reference"), ("LocalRefine", "reference"),
                 ("TemplateMatch", "template"), ("MapScore", "map"), ("ModelValidate", "map"), ("MaskCreate", "map"),
                 ("FitModel", "map")):
        inp = next(i for i in reg[t].inputs if i.name == n)
        assert {"DensityModify", "Sharpen", "ImportMap", "VolumeTools"} <= set(inp.types), (t, n)
        assert jobspec.input_classes(reg[t], inp), (t, n)            # "job:class" too
    # the dashboard's job-number map settings (Pick templates) list every map job
    from celeris import uimeta
    assert maps <= set(uimeta.MAP_JOBS), sorted(maps - set(uimeta.MAP_JOBS))


# --------------------------------------------------------------------------------------------- one job of each type
CODES = dict(map=1, map_nomask=2, half1_unfil=3, half2_unfil=4, sharpened=5, sharpened_masked=6, composite_map=7,
             template=8, mask=9, map_masked=10)


def _write(job, names, prefix="", base=0):
    for n in names:
        _fill(job, f"{prefix}{n}.mrc", base + CODES[n])


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    p = Project(str(tmp_path_factory.mktemp("maps") / "prj"))
    J = {}
    full = ("map", "map_nomask", "half1_unfil", "half2_unfil", "mask")
    for t in ("Refine3D", "LocalRefine", "TomoReconstructParticle", "TomoRefine3D", "Reconstruct", "Sieve",
              "SubParticles", "SubtomoRefine"):
        J[t] = p.new_job(t, dict(sym="C1"), [], "x")
        _write(J[t], full)
        p.set_status(J[t], "finished", dict(resolution_a=4.0, box=B, apix=APIX))
    J["InitialModel"] = p.new_job("InitialModel", dict(n_models=1), [], "one")
    _write(J["InitialModel"], full)
    p.set_status(J["InitialModel"], "finished", dict(resolution_a=9.0))
    J["InitialModel:2"] = p.new_job("InitialModel", dict(n_models=2), [], "two")
    J["SubtomoRefine:2"] = p.new_job("SubtomoRefine", dict(nref=2), [], "two")   # classes only with nref > 1
    for t in ("HeteroRefine", "Class3D", "ModeMaps", "Manifold3D", "StatePathway"):
        J[t] = p.new_job(t, {}, [], "k2")
    for t in ("InitialModel:2", "SubtomoRefine:2", "HeteroRefine", "Class3D", "ModeMaps", "Manifold3D",
              "StatePathway"):
        for k in (1, 2):
            _write(J[t], full, f"class{k:02d}_", 100 * k)
        p.set_status(J[t], "finished", dict(classes=2, class_table=[dict(cls=1, particles=10, resolution_a=6.0),
                                                                    dict(cls=2, particles=30, resolution_a=5.0)]))
    J["Sharpen"] = p.new_job("Sharpen", dict(refine=J["Refine3D"].id, cls=0), [J["Refine3D"]], "s")
    _write(J["Sharpen"], ("sharpened", "sharpened_masked", "mask"))
    p.set_status(J["Sharpen"], "finished", dict(resolution_a=3.9, b_factor=-50.0))
    J["DensityModify"] = p.new_job("DensityModify", dict(maps=J["Refine3D"].id), [J["Refine3D"]], "dm")
    _write(J["DensityModify"], ("map", "map_masked", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(J["DensityModify"], "finished", dict(resolution_a=3.7, box=B, apix=APIX))
    J["VolumeTools"] = p.new_job("VolumeTools", dict(operation="flip_hand", map=J["Refine3D"].id), [J["Refine3D"]], "v")
    _write(J["VolumeTools"], ("map", "map_nomask"))
    p.set_status(J["VolumeTools"], "finished", dict(operation="flip_hand", box=B, apix=APIX))
    J["MultiBody"] = p.new_job("MultiBody", {}, [], "mb")
    _write(J["MultiBody"], ("composite_map", "map", "map_nomask", "half1_unfil", "half2_unfil"))
    p.set_status(J["MultiBody"], "finished", {})
    J["HelicalSearch"] = p.new_job("HelicalSearch", dict(map=J["Refine3D"].id), [J["Refine3D"]], "hs")
    _write(J["HelicalSearch"], ("map",))
    p.set_status(J["HelicalSearch"], "finished", dict(rise_a=4.75, twist_deg=-1.0))
    J["HelicalSymmetry"] = p.new_job("HelicalSymmetry", dict(map=J["Refine3D"].id), [J["Refine3D"]], "hy")
    _write(J["HelicalSymmetry"], ("map",))
    p.set_status(J["HelicalSymmetry"], "finished", dict(rise_a=4.75, twist_deg=-1.0, helical_sym="C1",
                                                       routes=["map_search"]))
    J["AmyloidInitialModel"] = p.new_job("AmyloidInitialModel", {}, [], "am")
    _write(J["AmyloidInitialModel"], ("map",))
    p.set_status(J["AmyloidInitialModel"], "finished", dict(crossover_a=780.0, twist_deg=-1.1, rise_a=4.75))
    J["ModelMap"] = p.new_job("ModelMap", dict(model="m.cif", resolution_a=8.0), [], "mm")
    _write(J["ModelMap"], ("map", "map_nomask"))
    p.set_status(J["ModelMap"], "finished", dict(box=B, apix=APIX, resolution_a=8.0))
    J["TemplateMatch"] = p.new_job("TemplateMatch", dict(template=J["Refine3D"].id), [J["Refine3D"]], "tm")
    _write(J["TemplateMatch"], ("map", "template"))
    p.set_status(J["TemplateMatch"], "finished", dict(picks=3))
    J["TomoClass3D"] = p.new_job("TomoClass3D", dict(n_classes=2), [], "tc")      # class files as Class3D's
    for k in (1, 2):
        _write(J["TomoClass3D"], full, f"class{k:02d}_", 100 * k)
    p.set_status(J["TomoClass3D"], "finished", dict(classes=2, class_table=[dict(cls=1, particles=10, resolution_a=9.0),
                                                                            dict(cls=2, particles=30, resolution_a=8.0)]))
    J["ImportMap"] = p.new_job("ImportMap", dict(path="x.mrc", sym="D2"), [], "im")
    _write(J["ImportMap"], ("map", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(J["ImportMap"], "finished", dict(box=B, apix=APIX, sym="D2", half_maps=True))
    return p, J


# type (job key) -> (ref suffix, expected map value, half maps (h1, h2) or None, viewer's (masked) map value)
EXPECT = {
    "Refine3D": ("", 2, (3, 4), 1), "LocalRefine": ("", 2, (3, 4), 1), "InitialModel": ("", 2, (3, 4), 1),
    "InitialModel:2": ("", 202, (203, 204), 201), "HeteroRefine": (":1", 102, (103, 104), 101),
    "Class3D": ("", 202, (203, 204), 201), "ModeMaps": (":2", 202, (203, 204), 201),
    "Manifold3D": (":2", 202, (203, 204), 201), "StatePathway": (":2", 202, (203, 204), 201),
    "Sharpen": ("", 5, (3, 4), 6), "DensityModify": ("", 1, (3, 4), 10), "VolumeTools": ("", 2, None, 1),
    "MultiBody": ("", 7, (3, 4), 1), "TemplateMatch": ("", 1, None, 1), "ImportMap": ("", 1, (3, 4), 1),
    "HelicalSearch": ("", 1, None, 1), "HelicalSymmetry": ("", 1, None, 1), "ModelMap": ("", 2, None, 1), "AmyloidInitialModel": ("", 1, None, 1),
    "TomoReconstructParticle": ("", 2, (3, 4), 1), "TomoRefine3D": ("", 2, (3, 4), 1),
    "Reconstruct": ("", 2, (3, 4), 1), "Sieve": ("", 2, (3, 4), 1), "SubParticles": ("", 2, (3, 4), 1),
    "TomoClass3D": ("", 202, (203, 204), 201),
    "SubtomoRefine": ("", 2, (3, 4), 1), "SubtomoRefine:2": ("", 202, (203, 204), 201),
}


def test_every_map_type_has_a_case():
    reg = ji._reg()
    maps = {t for t in reg if "map" in ji.type_holds(t, reg)}
    assert maps <= {k.split(":")[0] for k in EXPECT}, sorted(maps - {k.split(":")[0] for k in EXPECT})


@pytest.mark.parametrize("key", sorted(EXPECT))
def test_loader_reads_the_right_map(P, key):
    p, J = P
    j = J[key]
    sfx, want, halves, shown = EXPECT[key]
    m = voltools.job_maps(p, f"{j.id}{sfx}")
    assert float(m["map"].mean()) == want, (key, float(m["map"].mean()))
    assert m["apix"] == pytest.approx(APIX)
    if halves is None:
        assert m["half1"] is None
    else:
        assert (float(m["half1"].mean()), float(m["half2"].mean())) == halves, key
    k = int(sfx[1:]) if sfx else 0
    v, a, path = jobs._reference_map(j, k)                       # the refinements' / Class3D's / TemplateMatch's reader
    assert float(v.mean()) == want and a == pytest.approx(APIX), (key, path)
    assert float(ab_read(ji.map_file(j, k)).mean()) == shown, key     # the viewer / map snapshots: the masked map
    assert "map" in ji.holds(p, j)
    assert ("halves" in ji.holds(p, j)) == (halves is not None), key


def ab_read(path):
    return voltools._read(path)[0]


def test_reference_paths_and_candidates(P):
    p, J = P
    assert jobs._reference(p, f"{J['HeteroRefine'].id}:2")[2].endswith("class 2")
    assert voltools.job_maps(p, J["ImportMap"].id)["sym"] == "D2"
    assert voltools.job_maps(p, J["Refine3D"].id)["resolution_a"] == 4.0
    for t, n in (("Refine3D", "reference"), ("MaskCreate", "map"), ("TemplateMatch", "template"), ("MapScore", "map")):
        ids = {c["id"] for c in ji.candidates(p, t, n)}
        assert {J[x].id for x in ("DensityModify", "Sharpen", "ImportMap", "VolumeTools", "MultiBody",
                                  "ModelMap")} <= ids, (t, ids)
    sh = {c["id"] for c in ji.candidates(p, "Sharpen", "refine")}
    assert J["ImportMap"].id in sh and J["Refine3D"].id in sh and J["DensityModify"].id not in sh
    assert J["VolumeTools"].id not in sh and J["TemplateMatch"].id not in sh       # no half maps
    # new_job checks what the job holds
    with pytest.raises(ValueError, match="half maps|holds no"):
        jobs.new_job(p, "Sharpen", {"refine": J["VolumeTools"].id}, {})
    with pytest.raises(ValueError):
        jobs.new_job(p, "DensityModify", {"maps": J["DensityModify"].id}, {})
    # a class map input sets the consumer's class field (MapScore map_class, TemplateMatch template_class)
    reg = ji._reg()
    _, st = ji.apply(p, reg["MapScore"], {"map": f"{J['Class3D'].id}:1"}, {}, reg)
    assert st["map_class"] == 1
    _, st = ji.apply(p, reg["TemplateMatch"], {"template": f"{J['HeteroRefine'].id}:2"}, {}, reg)
    assert st["template_class"] == 2


def test_map_to_box_reaches_the_pixel_size():
    """An off-centre blob in a map at 1.0 A/px moved to 1.37 A/px (no box size reaches it exactly: padded first) and
    back to a 64 box at 1.0 A/px lands where it was (rounding the box size to an even number put it 0.1-0.4 voxel off
    at the edge)."""
    v = _blobs(60, [(20.0, -7.0, 3.0)], sig=2.0)
    r, ap = voltools.resample(v, 1.0, 1.37, dev="cpu")
    assert ap == pytest.approx(1.37, rel=2e-4)
    out = jobs.map_to_box(r.numpy(), ap, 64, 1.0).numpy()
    c = np.arange(64) - 32
    w = np.clip(out, 0, None)
    w = w * (w > 0.2 * w.max())
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    com = np.array([(w * xx).sum(), (w * yy).sum(), (w * zz).sum()]) / w.sum()
    assert np.allclose(com, [20.0, -7.0, 3.0], atol=0.05), com
    same = jobs.map_to_box(v.numpy(), 1.0, 64, 1.0)                 # the same pixel size: only windowed
    assert torch.allclose(same[2:62, 2:62, 2:62], v)
    # an even map to a pixel size whose same field of view is an odd box (60 x 1.0 / 1.3 -> 46.2: resampled to 46, then
    # windowed into 64): the centre voxel stays the centre (it was one voxel off: (n - m) // 2 instead of n // 2 - m // 2)
    for n0, b0, ap1 in ((60, 64, 1.3), (60, 50, 1.3), (61, 64, 1.3)):
        v0 = _blobs(n0, [(9.0, -7.0, 5.0)], sig=2.0)
        o = jobs.map_to_box(v0.numpy(), 1.0, b0, ap1).numpy()
        c = np.arange(b0) - b0 // 2
        w = np.clip(o, 0, None)
        w = w * (w > 0.2 * w.max())
        zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
        com = np.array([(w * xx).sum(), (w * yy).sum(), (w * zz).sum()]) / w.sum() * ap1
        assert np.allclose(com, [9.0, -7.0, 5.0], atol=0.15), (n0, b0, com)


# --------------------------------------------------------------------------------------------- ImportMap
@pytest.fixture(scope="module")
def M(tmp_path_factory):
    """Synthetic map files: truth at 1.5 A/px in a 40 box; noisy half maps at 1.25 A/px in a 48 box (the same field of
    view: resampled on import); a mask on the map's grid; a non-cubic copy."""
    d = tmp_path_factory.mktemp("files")
    truth = _object(40, 9.0)
    g = torch.Generator().manual_seed(2)
    h = [voltools.resample(truth, 1.5, 1.25, 48, dev="cpu")[0] + 0.25 * torch.randn(48, 48, 48, generator=g)
         for _ in range(2)]
    r = torch.arange(40, dtype=torch.float32) - 20
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    mask = torch.clamp((15.0 - torch.sqrt(x ** 2 + y ** 2 + z ** 2)) / 3.0, 0, 1)
    f = dict(map=str(d / "emd_x.map"), half1=str(d / "h1.mrc"), half2=str(d / "h2.mrc"), mask=str(d / "mask.mrc"),
             flat=str(d / "flat.mrc"))
    ab._save_mrc(f["map"], truth, 1.5)
    ab._save_mrc(f["half1"], h[0], 1.25)
    ab._save_mrc(f["half2"], h[1], 1.25)
    ab._save_mrc(f["mask"], mask, 1.5)
    ab._save_mrc(f["flat"], truth[:, 4:36], 1.5)                    # 40 x 32 x 40 (z, y, x): padded to a cube
    p = Project(str(d / "prj"))
    reg = jobs.registry()

    def run(settings, label=""):
        j = jobs.new_job(p, "ImportMap", {}, settings, label)
        return p.job(j.id), reg["ImportMap"].run(p, j, log=lambda *a: None)
    full, s_full = run(dict(path=f["map"], half1=f["half1"], half2=f["half2"], mask=f["mask"], sym="c2"), "full")
    bare, s_bare = run(dict(path=f["map"], apix=1.6), "bare")
    link, s_link = run(dict(path=f["map"], link=True), "link")
    flat, s_flat = run(dict(path=f["flat"], resolution_a=7.5, flip_hand=True), "flat")
    import gzip
    import shutil
    f["gz"] = str(d / "emd_x.map.gz")                              # (as EMDB serves them)
    with open(f["map"], "rb") as fi, gzip.open(f["gz"], "wb") as fo:
        shutil.copyfileobj(fi, fo)
    gz, s_gz = run(dict(path=f["gz"], link=True), "gz")
    return dict(p=p, f=f, truth=truth, full=full, bare=bare, link=link, flat=flat, s_full=s_full, s_bare=s_bare,
                s_link=s_link, s_flat=s_flat, gz=gz, s_gz=s_gz)


def test_import_map_warns_on_mirrored_half_maps(M):
    """Model benchmark: two EMDB entries' deposited half maps are of the other hand than their map (cc of the
    halves' mean with the map 0.22 / 0.18 as deposited, 0.55 / 0.49 mirrored), and half-map refinement against them
    fitted noise. ImportMap measures both and warns; consistent halves give no warning."""
    p, f = M["p"], M["f"]
    s = M["s_full"]
    assert s["half_maps_cc"]["as_is"] > s["half_maps_cc"]["mirrored"] + 0.15
    assert not any("mirrored along z" in w for w in s["warnings"])
    d = os.path.dirname(f["half1"])
    for k in ("half1", "half2"):
        x, ap = voltools._read(f[k])
        ab._save_mrc(os.path.join(d, f"{k}_mirrored.mrc"), torch.as_tensor(np.ascontiguousarray(x[::-1])), ap)
    j = jobs.new_job(p, "ImportMap", {}, dict(path=f["map"], half1=os.path.join(d, "half1_mirrored.mrc"),
                                              half2=os.path.join(d, "half2_mirrored.mrc")), "mirrored halves")
    sm = jobs.registry()["ImportMap"].run(p, p.job(j.id), log=lambda *a: None)
    assert sm["half_maps_cc"]["mirrored"] > sm["half_maps_cc"]["as_is"] + 0.15
    assert any("half maps fit the map better mirrored along z" in w for w in sm["warnings"])


def test_import_map_files_and_summary(M):
    p, f = M["p"], M["f"]
    s = M["s_full"]
    assert s["box"] == 40 and s["apix"] == pytest.approx(1.5) and s["sym"] == "C2" and s["half_maps"]
    assert s["files"] == dict(map="copied", half1="written", half2="written", mask="copied"), s["files"]
    assert s["resolution_source"].startswith("half maps") and 2.9 < s["resolution_a"] < 12, s
    for n in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc", "fsc.json", "map_views.png", "fsc.png"):
        assert M["full"].find(n), n
    h1, ap = voltools._read(M["full"].find("half1_unfil.mrc"))
    assert h1.shape == (40,) * 3 and ap == pytest.approx(1.5)          # resampled onto the map's grid
    src, ap0 = voltools._read(f["half1"])
    assert np.allclose(h1, voltools.resample(src, ap0, 1.5, 40, dev="cpu")[0].numpy(), atol=1e-5)
    hm = 0.5 * (h1 + voltools._read(M["full"].find("half2_unfil.mrc"))[0])
    assert np.corrcoef(hm.ravel(), M["truth"].numpy().ravel())[0, 1] > 0.6     # (noise 0.2 per voxel, signal 0.15)
    assert ji.holds(p, M["full"]) == {"map", "halves", "mask"}
    b = M["s_bare"]
    assert b["files"] == dict(map="written") and b["apix"] == pytest.approx(1.6) and "resolution_a" not in b
    assert any("header says 1.5" in w for w in b["warnings"])
    assert voltools._read(M["bare"].find("map.mrc"))[1] == pytest.approx(1.6)
    assert ji.holds(p, M["bare"]) == {"map"}
    assert M["s_link"]["files"] == dict(map="linked") and os.path.islink(M["link"].find("map.mrc"))
    g = M["gz"].find("map.mrc")                                     # a .gz map: decompressed and copied, never linked
    assert M["s_gz"]["files"] == dict(map="copied") and not os.path.islink(g)
    assert np.allclose(voltools._read(g)[0], M["truth"].numpy(), atol=1e-6)
    assert not os.path.exists(os.path.join(M["gz"].path, "download"))
    fl = M["s_flat"]
    assert fl["box"] == 40 and fl["resolution_a"] == 7.5 and fl["resolution_source"] == "given" and fl["hand_flipped"]
    assert any("padded" in w for w in fl["warnings"])
    v = voltools._read(M["flat"].find("map.mrc"))[0]
    want = voltools.flip_hand(voltools._read(f["flat"])[0])           # padded about its centre as _read pads, mirrored
    assert np.allclose(v, want, atol=1e-5)
    with pytest.raises(ValueError, match="both half maps"):
        jobs.new_job(p, "ImportMap", {}, dict(path=f["map"], half1=f["half1"]))
    with pytest.raises(ValueError, match="path|emdb|pdb"):
        jobs.new_job(p, "ImportMap", {}, {})
    from celeris import uimeta
    assert uimeta.display_name("ImportMap") == "Import a map"
    from celeris import scheduler
    assert "ImportMap" in scheduler.LIGHT_JOBS


def test_import_map_as_input(M):
    p, full, bare = M["p"], M["full"], M["bare"]
    for t, n in (("Refine3D", "reference"), ("Class3D", "reference"), ("HeteroRefine", "references"),
                 ("TemplateMatch", "template"), ("MaskCreate", "map"), ("VolumeTools", "map"),
                 ("ModelValidate", "map"), ("MapScore", "map")):
        ids = {c["id"] for c in ji.candidates(p, t, n)}
        assert {full.id, bare.id} <= ids, (t, n)
    for t, n in (("Sharpen", "refine"), ("DensityModify", "maps"), ("Subtract", "mask"), ("LocalRefine", "mask"),
                 ("Modes3D", "mask")):
        ids = {c["id"] for c in ji.candidates(p, t, n)}
        assert full.id in ids and bare.id not in ids, (t, n, ids)
    with pytest.raises(ValueError, match="holds no"):
        jobs.new_job(p, "DensityModify", {"maps": bare.id}, {})
    m = jobs.load_mask(p, str(full.id), 32, 2.0)                       # a mask setting naming the job
    assert m.shape == (32,) * 3 and 0 <= m.min() and m.max() <= 1 and m.max() > 0.9
    with pytest.raises(ValueError, match="no mask"):
        jobs.load_mask(p, str(bare.id), 32, 2.0)
    nxt = [x["type"] for x in ji.suggest_next(p, full.id)]
    assert "Sharpen" in nxt and "DensityModify" in nxt and "Refine3D" in nxt
    assert "Sharpen" not in [x["type"] for x in ji.suggest_next(p, bare.id)]


def test_import_map_of_a_pdb_entry(M, monkeypatch):
    """pdb_id: the entry's model and its associated EMDB map (downloads stubbed); the job holds both, RefineModel /
    ModelValidate take them from it, the entry's reported resolution stands in for missing half maps."""
    import shutil
    from celeris import importmap, modelval
    p, f = M["p"], M["f"]
    monkeypatch.setattr(importmap, "pdb_entry_maps", lambda pid, timeout=30.0: dict(
        emdb_id="1234", others=["5678"], resolution_a=3.1, method="ELECTRON MICROSCOPY"))
    monkeypatch.setattr(importmap, "emdb_contour", lambda eid, timeout=20.0: None)

    def fake_emdb(eid, out_dir, halves=True, log=print):
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(f["map"], os.path.join(out_dir, f"emd_{eid}.mrc"))
        return dict(emdb_id=eid, files={})

    def fake_model(pid, out_dir, assembly="", timeout=60.0, log=print):
        dst = os.path.join(out_dir, f"{pid.lower()}.cif")
        shutil.copyfile(os.path.join(os.path.dirname(__file__), "data", "frag_protein.pdb"), dst)
        return dst
    monkeypatch.setattr(voltools, "fetch_emdb", fake_emdb)
    monkeypatch.setattr(modelval, "fetch_model", fake_model)
    reg = jobs.registry()
    j = jobs.new_job(p, "ImportMap", {}, dict(pdb_id="7abc"))
    assert j.name.endswith("7abc")
    s = reg["ImportMap"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert s["pdb_id"] == "7ABC" and s["emdb_id"] == "EMD-1234" and s["model"].endswith("model.cif"), s
    assert s["resolution_a"] == 3.1 and "PDB 7ABC" in s["resolution_source"], s
    assert any("EMD-5678" in w for w in s["warnings"]) and not s["half_maps"]
    assert ji.holds(p, j) == {"map", "model"} and modelval.model_file(j).endswith("model.cif")
    nxt = ji.suggest_next(p, j.id)
    assert nxt[0]["type"] == "RefineModel" and nxt[0]["inputs"] == {"map": j.id, "model_job": j.id}, nxt[:2]
    assert nxt[0]["settings"] == {"conformer": "auto"}
    for t in ("RefineModel", "ModelValidate"):
        ids = {c["id"] for c in ji.candidates(p, t, "model_job")}
        assert j.id in ids and M["bare"].id not in ids, (t, ids)
    with pytest.raises(ValueError, match="holds no"):
        jobs.new_job(p, "RefineModel", {"map": j.id, "model_job": M["bare"].id}, {})
    jobs.new_job(p, "RefineModel", {"map": j.id, "model_job": j.id}, {})     # (map and model from the one job)
    with pytest.raises(ValueError, match="PDB id"):
        jobs.new_job(p, "ImportMap", {}, dict(pdb_id="not an id"))


def test_jobs_run_on_an_imported_map(M):
    """MaskCreate (on the map without half maps: threshold from the map's own solvent), VolumeTools resample,
    Sharpen and DensityModify (its half maps) run on ImportMap jobs."""
    p, full, bare = M["p"], M["full"], M["bare"]
    reg = jobs.registry()
    quiet = dict(log=lambda *a: None)
    mk = jobs.new_job(p, "MaskCreate", {"map": bare.id}, {})
    s = reg["MaskCreate"].run(p, mk, **quiet)
    assert s["box"] == 40 and s["apix"] == pytest.approx(1.6) and s["volume_a3"] > 0
    vt = jobs.new_job(p, "VolumeTools", {"map": full.id}, dict(operation="resample", apix=2.0))
    s = reg["VolumeTools"].run(p, vt, **quiet)
    assert s["apix"] == pytest.approx(2.0) and s["box"] == 30 and s["half_maps"]
    sh = jobs.new_job(p, "Sharpen", {"refine": full.id}, dict(local_res=False, mask="refine"))
    s = reg["Sharpen"].run(p, sh, **quiet)
    assert s["resolution_a"] > 0 and s["box"] == 40
    dm = jobs.new_job(p, "DensityModify", {"maps": full.id}, dict(mask="input"))
    s = reg["DensityModify"].run(p, dm, **quiet)
    assert s["resolution_a"] > 0 and s["mask"].endswith("mask.mrc")
    # and the new map jobs are maps in turn: a mask on the density-modified map, a Refine3D reference choice
    assert p.job(dm.id).id in {c["id"] for c in ji.candidates(p, "Refine3D", "reference")}
    mk2 = jobs.new_job(p, "MaskCreate", {"map": dm.id}, {})
    assert reg["MaskCreate"].run(p, mk2, **quiet)["box"] == 40


# --------------------------------------------------------------------------------------------- the map catalog
def test_map_catalog(P):
    """Every volume of every finished job in the catalog (headers only), with its kind, class, grid and the job's
    resolution; `main` marks the file a job reference loads; a job taken off finished loses its rows, finishing
    again brings them back; deleting removes them; a project opened without a catalog fills it (backfill)."""
    p, J = P
    t = p.maps()
    by = {(int(r.job_id), int(r.cls), r.file): r for r in t.itertuples()}
    r3 = J["Refine3D"].id
    assert by[(r3, 0, "map_nomask.mrc")].kind == "map" and by[(r3, 0, "map.mrc")].kind == "masked"
    assert by[(r3, 0, "half1_unfil.mrc")].kind == "half1" and by[(r3, 0, "mask.mrc")].kind == "mask"
    assert by[(r3, 0, "map_nomask.mrc")].main and not by[(r3, 0, "map.mrc")].main
    assert by[(r3, 0, "map_nomask.mrc")].resolution_a == 4.0 and by[(r3, 0, "map.mrc")].box == B
    assert by[(J["ImportMap"].id, 0, "map.mrc")].kind == "imported" and by[(J["ImportMap"].id, 0, "map.mrc")].sym == "D2"
    assert by[(J["Sharpen"].id, 0, "sharpened.mrc")].kind == "sharpened"
    assert by[(J["Sharpen"].id, 0, "sharpened_masked.mrc")].kind == "masked"
    assert by[(J["DensityModify"].id, 0, "map.mrc")].kind == "map" and by[(J["DensityModify"].id, 0, "map.mrc")].main
    assert by[(J["MultiBody"].id, 0, "composite_map.mrc")].kind == "composite"
    h = J["HeteroRefine"].id
    assert by[(h, 2, "map_nomask.mrc")].resolution_a == 5.0 and by[(h, 2, "map_nomask.mrc")].main
    assert by[(J["TemplateMatch"].id, 0, "template.mrc")].kind == "other"
    assert set(t["kind"]) <= set(__import__("celeris.mapcatalog", fromlist=["KINDS"]).KINDS)
    # the chooser's rows: a reference where the file is what the job's reference loads and the input takes the job
    from celeris.mapcatalog import records
    rec = {(d["job_id"], d["cls"], d["file"]): d for d in records(p, "Refine3D", "reference")}
    assert rec[(J["DensityModify"].id, 0, "map.mrc")]["ref"] == str(J["DensityModify"].id)
    assert rec[(h, 1, "map_nomask.mrc")]["ref"] == f"{h}:1"
    assert rec[(r3, 0, "half1_unfil.mrc")]["ref"] is None             # a half map: imported when chosen
    # status changes: off finished -> no rows; finished again -> back; a new file appears
    j = J["VolumeTools"]
    p.set_status(j, "queued")
    assert not len(p.maps(job=j.id))
    _fill(j, "half1_unfil.mrc", 3)
    p.set_status(j, "finished", dict(operation="flip_hand", box=B, apix=APIX))
    assert set(p.maps(job=j.id)["kind"]) == {"map", "masked", "half1"}
    # backfill: the catalog emptied (a project from before it) is filled when the project is opened again
    with p._db() as c:
        c.execute("DELETE FROM maps")
        c.execute("DELETE FROM maps_indexed")
    n = len(t) + 1
    q = Project(p.root)
    with q._db() as c:
        assert c.execute("SELECT COUNT(*) FROM maps").fetchone()[0] == n
    # deleting a job removes its rows
    k = p.new_job("ImportMap", dict(path="y.mrc"), [], "gone")
    _write(k, ("map",))
    p.set_status(k, "finished", dict(box=B, apix=APIX))
    assert len(p.maps(job=k.id)) == 1
    p.delete_job(k)
    assert not len(p.maps().query(f"job_id == {k.id}"))


def test_dashboard_maps_and_own_file(M, tmp_path):
    """/api/project/maps lists the catalog for an input; /api/project/importmap makes an Import a map job of a file
    (the user's own, or one of the project's) - queued, run by the queue as a light job - and gives the same job for
    the same file again."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    p, f = M["p"], M["f"]
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    r = c.get("/api/project/maps", params=dict(type="Refine3D", input="reference"), headers=h)
    assert r.status_code == 200 and isinstance(r.json(), list), (r.status_code, r.text[:300])
    rows = r.json()
    full = M["full"].id
    assert any(r["job_id"] == full and r["kind"] == "imported" and r["ref"] == str(full) for r in rows), rows[:3]
    assert any(r["job_id"] == full and r["kind"] == "half1" and r["ref"] is None for r in rows)
    r = c.post("/api/project/importmap", json=dict(path=f["half1"], link=True), headers=h)
    assert r.status_code == 200, r.text
    d = r.json()
    j = p.job(d["id"])
    assert j.type == "ImportMap" and j.status in ("queued", "running", "finished") and not d["reused"]
    again = c.post("/api/project/importmap", json=dict(path=f["half1"], link=True), headers=h).json()
    assert again["id"] == d["id"] and again["reused"]
    assert c.post("/api/project/importmap", json={}, headers=h).status_code == 400
    import time
    reg = jobs.registry()
    t0 = time.time()                                              # the dashboard's queue may be running it (a busy
    while p.job(d["id"]).status == "running" and time.time() - t0 < 60:     # machine): the catalog indexes it when done
        time.sleep(0.2)
    if p.job(d["id"]).status == "queued":                         # (or has run it already)
        reg["ImportMap"].run(p, d["id"], log=lambda *a: None)
    assert p.maps(job=d["id"])["kind"].tolist() == ["imported"]


def test_upload_a_map_and_import_it(M, tmp_path):
    """A map that is not on the dashboard's machine: Upload… / drop sends it to /api/project/upload?kind=map (streamed into
    uploads/maps/, a name taken gets _2), and an Import a map job hard-links it (one copy of the bytes on disk, the job's
    file outlives the upload; a copy where the file system refuses the link). Wrong kinds and extensions are refused, and a model upload is as before (models/)."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    p, f = M["p"], M["f"]
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    data = open(f["map"], "rb").read()
    r = c.post("/api/project/upload", params=dict(kind="map", name="my map.mrc"), content=data, headers=h)
    assert r.status_code == 200, r.text
    rel = r.json()["path"]
    assert rel == "uploads/maps/my_map.mrc" and r.json()["bytes"] == len(data)
    again = c.post("/api/project/upload", params=dict(kind="map", name="my map.mrc"), content=data, headers=h).json()
    assert again["path"] == "uploads/maps/my_map_2.mrc"
    gz = c.post("/api/project/upload", params=dict(kind="map", name="emd_1.map.gz"), content=b"x", headers=h).json()
    assert gz["path"] == "uploads/maps/emd_1.map.gz"
    assert c.post("/api/project/upload", params=dict(kind="map", name="m.pdb"), content=b"x", headers=h).status_code == 400
    assert c.post("/api/project/upload", params=dict(kind="x", name="m.mrc"), content=b"x", headers=h).status_code == 400
    assert c.post("/api/project/upload", params=dict(kind="map", name="e.mrc"), content=b"", headers=h).status_code == 400
    assert not [n for n in os.listdir(p.abs(os.path.join("uploads", "maps"))) if ".part" in n]
    m = c.post("/api/project/upload", params=dict(name="m.pdb"), content=b"ATOM", headers=h).json()
    assert m["path"] == "models/m.pdb"
    j = jobs.new_job(p, "ImportMap", {}, dict(path=rel), "uploaded")
    s = jobs.registry()["ImportMap"].run(p, j, log=lambda *a: None)
    out = p.job(j.id).find("map.mrc")
    assert s["files"] == dict(map="copied") and not os.path.islink(out)
    probe = out + ".link-probe"         # (the upload linked into the job's folder: BeeGFS refuses hard links between
    try:                                # directories, and some file systems have none)
        os.link(p.abs(rel), probe)
        hard = True
        os.remove(probe)
    except OSError:
        hard = False
    if hard:
        assert os.path.samefile(out, p.abs(rel))                  # hard-linked: the same bytes, not a second copy
    else:
        assert not os.path.samefile(out, p.abs(rel))              # a copy where hard links do not work
    os.remove(p.abs(rel))
    assert open(out, "rb").read() == data                         # the job keeps it


def test_catalog_rows_are_json():
    """The chooser's rows go to the page as JSON: no NaN (an unknown resolution, pandas' missing values)."""
    from celeris.mapcatalog import _json_safe
    assert _json_safe(float("nan")) is None and _json_safe(np.float32(2.5)) == 2.5 and _json_safe("x") == "x"


def test_reference_size_check_flags_a_wrong_header():
    """A reference is resampled and cropped to the particles' grid by its header's pixel size: a header that says the
    default 1.0 A/px, or density far larger / smaller than the particles' mask, is reported (the size it implies)."""
    import numpy as np
    from celeris.jobs import reference_size_check
    n = 64
    r = np.sqrt(((np.indices((n, n, n)) - n // 2) ** 2).sum(0))
    ball = (r < 12).astype(np.float32)                       # 24 px across
    assert reference_size_check(ball, 4.0, 120.0, 4.0) == []   # 96 A in a 120 A mask: fine
    w = reference_size_check(ball, 1.0, 120.0, 4.0)           # header default: 24 A across
    assert len(w) == 2 and "1.000 A/px" in w[0] and "A across" in w[1]
    assert reference_size_check(ball, 1.0, 30.0, 1.0) == []    # really 1 A/px data: no complaint


def test_refinement_masks_are_reusable(tmp_path):
    """A refinement's own mask (mask.mrc) and Sharpen's (sharpen_mask.mrc) are masks for every mask input and setting,
    not only MaskCreate's: held when the file is there, loaded by load_mask."""
    import numpy as np
    from celeris import jobinputs, jobs, uimeta
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    m = np.zeros((16, 16, 16), np.float32)
    m[4:12, 4:12, 4:12] = 1
    r = prj.new_job("Refine3D", {})
    prj.write_mrc(r.out("mask.mrc"), m, 2.0)
    prj.set_status(r, "finished", {})
    s = prj.new_job("Sharpen", {})
    prj.write_mrc(s.out("sharpen_mask.mrc"), m, 2.0)
    prj.set_status(s, "finished", {})
    bare = prj.new_job("Refine3D", {})                 # finished without a mask file: holds none
    prj.set_status(bare, "finished", {})
    for j in (r, s):
        assert "mask" in jobinputs.holds(prj, prj.job(j.id))
        assert jobs.load_mask(prj, str(j.id), 16, 2.0).sum() == m.sum()
    assert "mask" not in jobinputs.holds(prj, prj.job(bare.id))
    assert {"Refine3D", "Sharpen", "TomoRefine3D"} <= set(uimeta.MASK_JOBS)


def test_import_map_halves_in_a_larger_box(tmp_path):
    """Half maps / a mask at the map's pixel size in a larger box with the same header origin: a centred cut (voxel
    n // 2 -> n // 2, even and odd boxes), voxel for voxel the map's grid, pixel size kept, and the warning says cut."""
    for nb, n in ((56, 40), (57, 41)):
        d = tmp_path / f"b{nb}"
        d.mkdir()
        big = torch.randn(nb, nb, nb, generator=torch.Generator().manual_seed(nb))
        small = voltools.window(big, n)
        for nm, v in (("m", small), ("h1", big), ("h2", 0.9 * big), ("k", big.clamp(0, 1))):
            ab._save_mrc(str(d / f"{nm}.mrc"), v, 1.5)
        p = Project(str(d / "prj"))
        j = jobs.new_job(p, "ImportMap", {}, dict(path=str(d / "m.mrc"), half1=str(d / "h1.mrc"),
                                                  half2=str(d / "h2.mrc"), mask=str(d / "k.mrc")))
        s = jobs.registry()["ImportMap"].run(p, j, log=lambda *a: None)
        h1, ap = voltools._read(p.job(j.id).find("half1_unfil.mrc"))
        k, _ = voltools._read(p.job(j.id).find("mask.mrc"))
        assert h1.shape == (n,) * 3 and ap == pytest.approx(1.5)
        assert np.array_equal(h1, small.numpy()) and np.array_equal(k, small.clamp(0, 1).numpy())
        assert any("cut to the map's" in w for w in s["warnings"]) and not any("resampled" in w for w in s["warnings"])


def test_filtered_maps_keep_the_refinement_symmetry(tmp_path):
    """A Sharpen / DensityModify map (and one of the other) is read with its refinement's symmetry: neither records
    one, and a C3 map read as C1 made ModelFromSequence count the copies' sites as rivals (nothing placed) and FitModel's
    sym auto dock in C1. A map job that states its own symmetry, or a filter of a map without one, is unchanged."""
    p = Project(str(tmp_path / "prj"))
    full = ("map", "map_nomask", "half1_unfil", "half2_unfil", "mask")
    r = p.new_job("Refine3D", dict(sym="c3"), [], "r")
    _write(r, full)
    p.set_status(r, "finished", dict(resolution_a=4.0, box=B, apix=APIX))
    sh = p.new_job("Sharpen", dict(refine=r.id, cls=0), [r], "s")
    _write(sh, ("sharpened", "sharpened_masked", "mask"))
    p.set_status(sh, "finished", dict(resolution_a=3.9, b_factor=-50.0))
    dm = p.new_job("DensityModify", dict(maps=r.id), [r], "dm")
    _write(dm, ("map", "map_masked", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(dm, "finished", dict(resolution_a=3.7, box=B, apix=APIX))
    dm2 = p.new_job("DensityModify", dict(maps=dm.id), [dm], "dm2")     # (a chain of filters)
    _write(dm2, ("map", "map_masked", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(dm2, "finished", dict(resolution_a=3.6, box=B, apix=APIX))
    for j in (r, sh, dm, dm2):
        assert voltools.job_maps(p, j.id, halves=False)["sym"] == "C3", j.name
    imp = p.new_job("ImportMap", {}, [], "imp")
    _write(imp, ("map",))
    p.set_status(imp, "finished", dict(box=B, apix=APIX))
    dmi = p.new_job("DensityModify", dict(maps=imp.id), [imp], "dmi")
    _write(dmi, ("map", "map_masked", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(dmi, "finished", dict(resolution_a=3.7, box=B, apix=APIX))
    assert voltools.job_maps(p, dmi.id, halves=False)["sym"] is None
    own = p.new_job("DensityModify", dict(maps=r.id), [r], "own")
    _write(own, ("map", "map_masked", "half1_unfil", "half2_unfil", "mask"))
    p.set_status(own, "finished", dict(resolution_a=3.7, box=B, apix=APIX, sym="D3"))
    assert voltools.job_maps(p, own.id, halves=False)["sym"] == "D3"


def test_nothing_placed_message_names_the_gap():
    """ModelFromSequence's error when nothing was placed: fragments over z_min failed the gap, and a map without a
    stated symmetry is pointed at (the case: z 16.9 / 15.8 / 13.9 over z_min 5 on a C3 map read as C1)."""
    from celeris.seqmodel import unplaced_message
    un = [dict(key="F/1", best_z=16.89, copies=1), dict(key="VL/1", best_z=15.85, copies=1)]
    m = unplaced_message(un, 5.0, 1.0, None)
    assert "gap >= gap_min 1" in m and "failed the gap" in m and "states none" in m, m
    assert "states none" not in unplaced_message(un, 5.0, 1.0, "C3")
    assert "states none" in unplaced_message(un, 5.0, 1.0, "none")
    low = unplaced_message([dict(key="F/1", best_z=3.2, copies=1)], 5.0, 1.0, None)
    assert "failed the gap" not in low


def test_import_map_of_an_emdb_entry_with_link_keeps_its_files(M, monkeypatch):
    """emdb_id + link: the entry is downloaded into the job's download folder, which is removed at the end; the map and
    half maps were linked to those files and left dangling. Downloaded files are never linked."""
    import shutil
    from celeris import importmap
    p, f = M["p"], M["f"]
    monkeypatch.setattr(importmap, "emdb_contour", lambda eid, timeout=20.0: None)

    def fake_emdb(eid, out_dir, halves=True, log=print):
        os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(f["map"], os.path.join(out_dir, f"emd_{eid}.mrc"))
        for h in (1, 2):
            shutil.copyfile(f["map"], os.path.join(out_dir, f"emd_{eid}_half_map_{h}.mrc"))   # (same grid: linkable)
        return dict(emdb_id=eid, files={})
    monkeypatch.setattr(voltools, "fetch_emdb", fake_emdb)
    j = jobs.new_job(p, "ImportMap", {}, dict(emdb_id="1234", link=True))
    s = jobs.registry()["ImportMap"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    for name in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):
        path = j.find(name)
        assert path and os.path.exists(path) and not os.path.islink(path), (name, s["files"])
