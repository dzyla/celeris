# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Erased density of a Create mask job (MaskCreate `erase`; masking.erase_map, the mask editor's Erase density): the
map's low-passed density is set to 0 inside / outside a sphere before the mask is made, the editor's preview at full
size is the saved job's mask.mrc, the automatic threshold is the map's as it is, jobs without the setting are unchanged
and nonsense is refused with the form to use. CPU, seconds.

    pytest -q tests/test_mask_erase.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import jobs, jobspec, maskedit, masking as mk
from celeris.maputil import read_mrc
from celeris.project import Project

N, APIX = 64, 2.0
C = N * APIX / 2                                    # the box centre, A from the corner (voxel i at i x APIX)


def _refinement(p, seed=0):
    """A finished Refine3D job with half maps: two domains 28 A apart along x, a small detached blob and noise."""
    rng = np.random.default_rng(seed)
    r = np.arange(N) * APIX
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    g = lambda dx, dy, dz, s: np.exp(-((x - C - dx) ** 2 + (y - C - dy) ** 2 + (z - C - dz) ** 2) / (2 * s * s))
    v = (g(-14, 0, 0, 7) + g(14, 0, 0, 7) + 0.4 * g(0, 32, 20, 4)).astype(np.float32)
    j = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    h1, h2 = (v + 0.04 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    for name, m in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
        p.write_mrc(j.out(name), m, APIX)
    p.set_status(j, "finished", dict(resolution_a=8.0, sym="C1"))
    return j, h1, h2


@pytest.fixture
def prj(tmp_path):
    maskedit._editors.clear()
    p = Project(str(tmp_path / "prj"))
    return p, *_refinement(p)


def _at(m, xyz):
    """The value of a map (z, y, x) at the voxel nearest a point given in A (x, y, z)."""
    i = [int(round(a / APIX)) for a in xyz[::-1]]
    return float(m[tuple(i)])


def test_erase_inside_removes_that_density(prj):
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    s = ed.suggest()["settings"]
    plain = ed.compute(s)
    er = dict(s, erase=[f"inside {C + 14} {C} {C} 20"])          # the second domain, and the neck up to C - 6
    r = ed.compute(er)
    assert r["thr"] == plain["thr"]                                 # the threshold: the map's before erasing
    assert r["zero"] is not None and r["zero"].any() and not (r["core"] & r["zero"]).any()
    assert r["core"].sum() < 0.7 * plain["core"].sum()
    full, full0 = ed.full(er).numpy(), ed.full(s).numpy()
    assert _at(full0, (C + 14, C, C)) == pytest.approx(1.0) and _at(full, (C + 14, C, C)) < 1e-6
    assert _at(full, (C - 14, C, C)) == pytest.approx(1.0)       # the other domain stays
    st = ed.preview(er, level=0.3)
    assert st["erased_a3"] > 5000 and st["density_cut"] < 0.01    # erased density is not "cut off"
    assert not any("cuts the density" in w for w in st["warnings"])


def test_erase_outside_keeps_only_the_sphere(prj):
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    s = ed.suggest()["settings"]
    r = ed.compute(dict(s, erase=[f"outside {C - 14} {C} {C} 12"]))
    assert r["core"].any() and not (r["core"] & r["zero"]).any()
    full = ed.full(dict(s, erase=[f"outside {C - 14} {C} {C} 12"])).numpy()
    assert _at(full, (C - 14, C, C)) == pytest.approx(1.0)
    assert _at(full, (C + 14, C, C)) < 1e-6 and _at(full, (C, C + 32, C + 20)) < 1e-6     # the domain, the blob
    # several spheres: the union of what each erases, in any order
    a, b = f"inside {C - 14} {C} {C} 6", f"outside {C} {C} {C} 30"
    z1 = mk.erased_voxels(32, N, APIX, (a, b))
    z2 = mk.erased_voxels(32, N, APIX, (b, a))
    assert np.array_equal(z1, z2) and np.array_equal(z1, mk.erased_voxels(32, N, APIX, (a,))
                                                     | mk.erased_voxels(32, N, APIX, (b,)))


def test_erased_sphere_lines_up_with_the_map_voxels():
    """On the map's own grid (nb = n) a working voxel is the map's voxel i at i x apix: an erased sphere is exactly the
    voxels within r of its centre in that frame (the frame the viewer hides them in)."""
    z = mk.erased_voxels(N, N, APIX, ("inside 40 50 60 9",))
    i = np.arange(N) * APIX
    d2 = (i[:, None, None] - 60) ** 2 + (i[None, :, None] - 50) ** 2 + (i[None, None, :] - 40) ** 2
    assert np.array_equal(z, d2 <= 81)
    lp = torch.ones(N, N, N)
    e = mk.erase_map(lp, z)
    assert float(lp.min()) == 1.0 and float(e[30, 25, 20]) == 0.0 and float(e.sum()) == N ** 3 - int(z.sum())
    assert mk.erase_map(lp, None) is lp


def test_editor_preview_is_the_saved_job_with_erasures(prj):
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    s = dict(ed.suggest()["settings"], erase=[f"inside {C + 14} {C} {C} 20", f"outside {C} {C} {C} 40"],
             markers=[f"remove sphere {C - 20} {C} {C} 4"], extend_a=4.0)
    job = maskedit.save(p, j.id, s, label="erased")
    assert job.params["erase"] == list(s["erase"]) or tuple(job.params["erase"]) == tuple(s["erase"])
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    saved, _ = read_mrc(p.job(job.id).find("mask.mrc"))
    full = ed.full(s).numpy()
    assert np.abs(saved - full).max() < 1e-4
    back = maskedit.settings_of_params(p.job(job.id).params)
    assert back["erase"] == s["erase"] and np.abs(ed.full(back).numpy() - saved).max() < 1e-6
    summ = p.summary_of(p.job(job.id))
    assert summ["erase"] == s["erase"] and summ["erased_a3"] > 5000
    assert not any("outside the mask" in w for w in summ["warnings"])
    # typed in the form: one string, ";" between spheres
    spec = jobs.registry()["MaskCreate"]
    v = jobspec.coerce(spec.settings, dict(erase="inside 1 2 3 4; outside 5 6 7 8"))
    assert v["erase"] == ("inside 1 2 3 4", "outside 5 6 7 8")
    assert maskedit.settings_of_params(dict(p.job(job.id).params, erase="; ".join(s["erase"])))["erase"] == s["erase"]


def test_old_jobs_without_erase_are_bit_for_bit(prj):
    """A job stored before `erase`: the setting at its default and the mask exactly make_mask's without it."""
    p, j, h1, h2 = prj
    old = p.new_job("MaskCreate", dict(map=j.id, lowpass_a=10.0, threshold=0.2, extend_a=3.0, soft_a=6.0, keep_frac=0.05,
                                       n_segments=12, segments=[], include=[], exclude=[], invert=False,
                                       markers=[], strokes=[]), [p.job(j.id)], "old")
    assert "erase" not in old.params
    assert jobspec.settings_of(old, mk.MaskCreateSettings).erase == ()
    assert maskedit.settings_of_params(old.params)["erase"] == []
    jobs.registry()["MaskCreate"].run(p, old, log=lambda *a: None)
    m, _ = read_mrc(p.job(old.id).find("mask.mrc"))
    from celeris import gpu
    on = gpu.default() if torch.device(gpu.default()).type == "mps" else "cpu"      # (MPS: on the job's device)
    ref, _, _ = mk.make_mask(torch.as_tensor(0.5 * (h1 + h2)).to(on), APIX, lowpass_a=10.0, threshold=0.2,
                             extend_a=3.0, soft_a=6.0, keep_frac=0.05, n_segments=12)
    assert np.array_equal(m, ref.cpu().numpy())
    assert "erase" not in p.summary_of(p.job(old.id))


def test_nonsense_is_refused_with_the_form(prj):
    p, j, *_ = prj
    for bad in ("inside 1 2 3", "below 1 2 3 4", "outside 1 2 3 -4", "inside 1 2 3 0", "inside a b c d", ""):
        with pytest.raises(ValueError, match="inside x y z r"):
            mk.parse_erase(bad)
    assert mk.parse_erase("Outside 1, 2, 3, 4") == dict(side="outside", xyz=[1.0, 2.0, 3.0], r=4.0)
    with pytest.raises(ValueError, match="inside x y z r"):
        mk.mask_job(p, j.id, mk.MaskCreateSettings(erase=("inside 1 2 3",)))
    ed = maskedit.editor(p, j.id)
    with pytest.raises(ValueError, match="inside x y z r"):
        ed.preview(dict(ed.suggest()["settings"], erase=["remove 1 2 3 4"]))
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    c = TestClient(create(os.path.join(p.root, "..", "web"), project_dir=p.root))
    r = c.post("/api/project/maskedit/preview", json=dict(ref=str(j.id), settings=dict(erase=["inside 1 2"])))
    assert r.status_code == 400 and "inside x y z r" in r.json()["detail"]


def test_threshold_at_or_below_zero_warns(prj):
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    out = ed.preview(dict(ed.suggest()["settings"], thr_mode="value", threshold=-0.01,
                          erase=[f"inside {C} {C} {C} 10"]), level=0.3)
    assert any("not above 0" in w for w in out["warnings"])
    assert mk.erase_notes((), -1.0) == [] and mk.erase_notes(("inside 1 2 3 4",), 0.1) == []


def test_job_figure_shows_the_erased_map(prj, monkeypatch):
    """mask.png (and the density-outside number) are drawn from the map as erased: 0 inside an erased sphere, the map
    as it is elsewhere."""
    p, j, h1, h2 = prj
    got = {}
    monkeypatch.setattr(mk, "_figure", lambda path, vmap, *a, **k: got.setdefault("vmap", vmap))
    ed = maskedit.editor(p, j.id)
    s = dict(ed.suggest()["settings"], erase=[f"inside {C + 14} {C} {C} 12"])
    job = maskedit.save(p, j.id, s, label="fig")
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    v, avg = got["vmap"], 0.5 * (h1 + h2)
    assert _at(v, (C + 14, C, C)) == 0.0 and _at(v, (C - 14, C, C)) == pytest.approx(_at(avg, (C - 14, C, C)), rel=1e-5)
    zero = mk.erased_voxels(N, N, APIX, s["erase"])
    assert np.all(v[zero] == 0) and np.allclose(v[~zero], avg[~zero], atol=1e-6)


def _brute(nb, n, apix, erase):
    """erased_voxels the plain way: float64 distances over the whole grid."""
    c = np.arange(nb) * (n * apix / nb)                 # working voxel j at j x vox (_resize's frame)
    out = np.zeros((nb, nb, nb), bool)
    for t in erase:
        e = mk.parse_erase(t)
        x, y, z = e["xyz"]
        ball = ((c - z) ** 2)[:, None, None] + ((c - y) ** 2)[None, :, None] + ((c - x) ** 2)[None, None, :] <= e["r"] ** 2
        out |= ball if e["side"] == "inside" else ~ball
    return out


def test_erased_voxels_on_the_bounding_box_only():
    """erased_voxels computes each sphere on its bounding box (float32): the same voxels as the whole-grid way, for
    spheres inside, across the edge and outside the box, on working grids finer and coarser than the map's."""
    cases = [("inside 40 50 60 9",), ("inside 0 0 0 11", "outside 64 64 64 20"), ("inside 500 500 500 5",),
             ("outside -50 -50 -50 3",), ("inside 63.5 12.25 100 7.5", "inside 20 20 20 0.5")]
    for nb in (N, 32, 47):
        for e in cases:
            assert np.array_equal(mk.erased_voxels(nb, N, APIX, e), _brute(nb, N, APIX, e)), (nb, e)
    assert mk.sphere_voxels(np.arange(10.0), (100, 0, 0), 2) == (None, None)


def test_fill_holes_does_not_bring_an_erased_sphere_back(prj):
    """A sphere erased inside a domain is a cavity closed off from the solvent: fill_holes must leave it erased, in the
    editor and in the saved job alike."""
    p, j, *_ = prj
    ed = maskedit.editor(p, j.id)
    s = dict(ed.suggest()["settings"], fill_holes=True, erase=[f"inside {C - 14} {C} {C} 5"], extend_a=0.0, soft_a=0.0)
    r = ed.compute(s)
    assert r["zero"].any() and not (r["core"] & r["zero"]).any()
    # the cavity is enclosed: without the erase taking precedence fill_holes would close it
    from scipy import ndimage
    assert (ndimage.binary_fill_holes(r["core"]) & r["zero"]).any()
    full = ed.full(s).numpy()
    assert _at(full, (C - 14, C, C)) < 1e-6 and _at(full, (C - 14, C + 10, C)) == pytest.approx(1.0)
    job = maskedit.save(p, j.id, s, label="cavity")
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    saved, _ = read_mrc(p.job(job.id).find("mask.mrc"))
    assert np.abs(saved - full).max() < 1e-4
    # outside: only the sphere's inside stays, filled or not
    o = ed.compute(dict(s, erase=[f"outside {C - 14} {C} {C} 9"]))
    assert o["core"].any() and not (o["core"] & o["zero"]).any()


def test_a_comma_split_entry_says_how_to_type_it():
    """A form field splits entries on commas: "inside 10, 20, 30, 5" arrives as "inside 10", "20", ... - refused, with
    the message saying spaces between the numbers and ';' between entries (as markers' and strokes')."""
    spec = jobs.registry()["MaskCreate"]
    v = jobspec.coerce(spec.settings, dict(erase="inside 10, 20, 30, 5"))
    with pytest.raises(ValueError, match="separated by spaces"):
        [mk.parse_erase(e) for e in v["erase"]]
    for parse, bad in ((mk.parse_marker, "remove domain 10"), (mk.parse_stroke, "remove 10")):
        with pytest.raises(ValueError, match="separated by spaces"):
            parse(bad)
    assert mk.parse_erase("inside 10, 20, 30, 5")["xyz"] == [10.0, 20.0, 30.0]      # one entry given whole


ERASE_JS = os.path.join(os.path.dirname(mk.__file__), "web", "erasegeom.js")
NODE = __import__("shutil").which("node")


def _js(body, data):
    """Runs JS with G = erasegeom, D = the data; it returns a JSON value."""
    import json
    import subprocess
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, ERASE_JS], input=json.dumps(data), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_editor_erases_the_voxels_the_job_erases():
    """web/erasegeom.js (the editor's view and preview): on a payload of the whole box at the map's own grid (shown
    voxel i at i x pixel size, as map voxel i and as masking.erased_voxels' grid when nb = n) its Å frame and sphere
    test zero exactly the voxels masking.erased_voxels does; its preview paints the
    same ball, inside or outside, within the sphere's box; the wheel steps at least 1 Å; a large sphere only takes a
    press at its centre or rim; a depth step along the ray keeps the screen position."""
    nb = N
    erase = ["Inside 40 50 60 9", "outside 64 64 64 50", "inside 3.5, 120, 7, 12.25"]       # (the side in any case)
    got = _js("""
      const h = {shape: [D.nb, D.nb, D.nb], crop_start: [0, 0, 0], crop_size: [D.n, D.n, D.n]};
      const ax = G.axes(h, [0, 0, 0], D.apix), sh = h.shape, size = sh[0] * sh[1] * sh[2];
      const er = G.erase(new Uint8Array(size).fill(200), sh, ax, D.erase, 7);
      const one = G.parse([D.erase[0]])[0], f = new Uint8Array(size).fill(255);
      const box = G.sphereBox(ax, one.c, one.r);
      G.paint(f, sh, ax, box, one.c, one.r, false);
      const g = new Uint8Array(size).fill(255);
      G.paint(g, sh, ax, [0, 0, 0, sh[0], sh[1], sh[2]], one.c, one.r, true);
      const radii = [1, 2, 5, 6, 12, 40].map(r => [G.wheelRadius(r, true, 80), G.wheelRadius(r, false, 80)]);
      const grabs = [[5, 300, 1000, 800], [150, 300, 1000, 800], [295, 300, 1000, 800], [50, 100, 1000, 800], [150, 100, 1000, 800], [80, 170, 1000, 800]]
        .map(a => G.grab(...a));
      const cam = {pan: [0.1, -0.2], dist: 3, focal: 1.8}, c = [0.3, 0.2, 0.1], m = G.alongRay(c, cam, 0.25);
      const scr = p => { const tp = (cam.dist - p[2]) / cam.focal; return [(p[0] + cam.pan[0]) / tp, (p[1] + cam.pan[1]) / tp]; };
      return {zero: Array.from(er, v => v === 7 ? 1 : 0), box, f: Array.from(f), g: Array.from(g), radii, grabs,
              moved: Math.hypot(...m.map((v, k) => v - c[k])), deeper: m[2] < c[2], s0: scr(c), s1: scr(m),
              bad: G.parse(['inside 1 2 3', 'below 1 2 3 4', 'inside 1 2 3 0', 'OUTSIDE 1 2 3 4'])};
    """, dict(nb=nb, n=N, apix=APIX, erase=erase))
    ref = mk.erased_voxels(nb, N, APIX, erase)
    assert np.array_equal(np.array(got["zero"], bool).reshape(nb, nb, nb), ref)
    ball = mk.erased_voxels(nb, N, APIX, erase[:1])
    f = np.array(got["f"]).reshape(nb, nb, nb)
    z0, y0, x0, z1, y1, x1 = got["box"]
    inbox = np.zeros_like(ball)
    inbox[z0:z1, y0:y1, x0:x1] = True
    assert not (ball & ~inbox).any()                                  # the box holds the whole ball
    assert np.array_equal(f == 0, ball) and np.array_equal(f == 128, inbox & ~ball) and (f[~inbox] == 255).all()
    g = np.array(got["g"]).reshape(nb, nb, nb)
    assert np.array_equal(g == 0, ~ball) and np.array_equal(g == 128, ball)
    assert got["radii"] == [[2, 1], [3, 1], [6, 4], [7, 5], [13, 11], [43, 37]]
    # the handle, inside a big one (no), its rim, inside a small one, outside it (no), inside one of 42.5 % (no)
    assert got["grabs"] == [True, False, True, True, False, False]
    assert got["moved"] == pytest.approx(0.25) and got["deeper"]
    assert np.allclose(got["s0"], got["s1"])
    assert got["bad"] == [dict(out=True, c=[1, 2, 3], r=4)]


@pytest.mark.skipif(NODE is None, reason="needs node")
@pytest.mark.parametrize("box,size,start,off", [(200, 96, 0, 0), (135, 64, 0, 0), (100, 50, 7, 3), (161, 77, 11, 2)])
def test_the_editor_frame_of_a_pooled_payload(box, size, start, off):
    """A payload smaller than the box (gallery._downsample: adaptive average pooling of the crop): each shown voxel's
    Å position in web/erasegeom.js axes - and maskedit.cell_centres, the mask overlay's - is the mean of the map voxels
    it averages, read from an index ramp pushed through the same pooling (crop start and a non-cubic file's offset
    included). The old (i + 0.5) crop / shape - 0.5 was up to half a voxel off where crop / shape is not whole."""
    from celeris import gallery
    r = np.arange(box, dtype=np.float32)
    crop = box - start
    ramps = [np.broadcast_to(r[start:, None, None], (crop,) * 3), np.broadcast_to(r[None, start:, None], (crop,) * 3),
             np.broadcast_to(r[None, None, start:], (crop,) * 3)]
    pooled = [gallery._downsample(np.ascontiguousarray(a), size) for a in ramps]
    sh = list(pooled[0].shape)
    means = [pooled[0][:, 0, 0], pooled[1][0, :, 0], pooled[2][0, 0, :]]     # z, y, x: map voxels averaged per cell
    got = _js("""const h = {shape: D.sh, crop_start: [D.cs, D.cs, D.cs], crop_size: [D.c, D.c, D.c]};
                 return G.axes(h, [D.off, D.off, D.off], D.apix).map(a => Array.from(a));""",
              dict(sh=sh, cs=start, c=crop, off=off, apix=APIX))
    for a in range(3):
        want = (means[a].astype(np.float64) + off) * APIX
        assert np.allclose(got[a], want, atol=1e-4), (a, np.abs(np.array(got[a]) - want).max())
        assert np.allclose(maskedit.cell_centres(start, crop, sh[a]), means[a], atol=1e-4)    # map voxels, no offset
    if crop % size:
        old = (start + (np.arange(sh[2]) + 0.5) * crop / sh[2] - 0.5 + off) * APIX
        assert np.abs(old - (means[2] + off) * APIX).max() > 0.1 * APIX              # the formula this replaces


def _payload_head(b):
    import json
    import struct
    n = struct.unpack("<I", b[:4])[0]
    return json.loads(b[4:4 + n])


@pytest.mark.parametrize("kw", [dict(crop=False), dict(frame_a=1e6), dict()])
def test_a_non_cubic_payload_reports_the_files_extent(tmp_path, kw):
    """gallery._cube / _cube_a cut a cube about the box centre; on a short axis it ends at the file's edge, and the
    payload's crop_start / crop_size are what was cut (a 100 x 200 x 200 map at size 160: z 0..100, not 0..150)."""
    from celeris import gallery
    from celeris.maputil import write_mrc
    z, y, x = np.meshgrid(*(np.arange(s) - s / 2 for s in (100, 200, 200)), indexing="ij")
    v = (np.exp(-(x ** 2 + y ** 2 + z ** 2) / (2 * 30.0 ** 2))
         + 0.02 * np.random.default_rng(0).standard_normal(z.shape)).astype(np.float32)
    p = write_mrc(str(tmp_path / "flat.mrc"), v, APIX)
    h = _payload_head(gallery.volume_payload(p, 160, dust=False, **kw))
    for a in range(3):
        assert 0 <= h["crop_start"][a] and h["crop_start"][a] + h["crop_size"][a] <= v.shape[a], (a, h)
    if kw:                                                  # the whole file (crop off, a frame wider than the box)
        assert h["crop_start"] == [0, 0, 0] and h["crop_size"] == [100, 200, 200] and h["shape"] == [80, 160, 160]
    assert h["crop"] == max(h["crop_size"])
    assert h["apix"] == pytest.approx(APIX * h["crop"] / max(h["shape"]))


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_editor_frame_of_a_non_cubic_pooled_payload(tmp_path):
    """The shown voxels of a non-cubic map (100 x 200 x 200 at size 160, shape 80 x 160 x 160) sit at their pooling
    cells' mean voxels on every axis, from the payload's own header (erasegeom.axes and maskedit.cell_centres),
    with the editor's padding offset (z 50: the map in a 200 cube)."""
    from celeris import gallery
    from celeris.maputil import write_mrc
    shape = (100, 200, 200)
    p = write_mrc(str(tmp_path / "flat.mrc"), np.zeros(shape, np.float32) + np.arange(200, dtype=np.float32), APIX)
    h = _payload_head(gallery.volume_payload(p, 160, dust=False, crop=False))
    sh, cs, cz = h["shape"], h["crop_start"], h["crop_size"]
    means = []
    for a in range(3):
        idx = np.arange(shape[a], dtype=np.float32).reshape([-1 if b == a else 1 for b in range(3)])
        ramp = np.ascontiguousarray(np.broadcast_to(idx, shape))
        pooled = gallery._downsample(ramp, 160)
        assert list(pooled.shape) == sh
        means.append(np.moveaxis(pooled, a, 0)[:, 0, 0].astype(np.float64))
    off_xyz = [0, 0, 50]
    got = _js("return G.axes(D.h, D.off, D.apix).map(a => Array.from(a));", dict(h=h, off=off_xyz, apix=APIX))
    for a in range(3):
        assert np.allclose(maskedit.cell_centres(cs[a], cz[a], sh[a]), means[a], atol=1e-4), a
        assert np.allclose(got[a], (means[a] + off_xyz[2 - a]) * APIX, atol=1e-4), a
