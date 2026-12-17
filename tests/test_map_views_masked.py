# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The map views of a refinement come in two files (plots3d.map_views_pair, from jobs.refinement_report): map_views.png
= the map not masked with the mask's outline, map_views_masked.png = the map x the mask; without a mask only the first
(the particle sphere outlined), so an older masked file cannot stand for the run. The class summary of multi-class
jobs does the same per class, and refreshdiag draws both again from an older job's files. Synthetic maps, CPU, seconds.

    pytest -q tests/test_map_views_masked.py
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from celeris import plots3d
from celeris.abinitio import euler_to_matrix
from celeris.jobs import _unmasked_views, refinement_report
from celeris.maputil import write_mrc

N, APIX = 32, 3.0


def _map_and_mask(seed=0):
    """A lumpy particle in solvent noise (non-zero everywhere) and a soft ellipsoid mask around it."""
    rng = np.random.default_rng(seed)
    g = np.arange(N, dtype=np.float32) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    v = 0.3 * rng.normal(size=(N, N, N)).astype(np.float32)
    for _ in range(25):
        c = rng.normal(0, 3, 3)
        v += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.5 ** 2)).astype(np.float32)
    r = np.sqrt((x / 10.0) ** 2 + (y / 8.0) ** 2 + (z / 7.0) ** 2)
    mask = np.clip(1.5 - r, 0, 1).astype(np.float32)                  # 1 inside r < 0.5, 0 beyond r = 1.5
    return v, mask


def _report(d, maps, masks, nomask=None, **kw):
    n_p = 60
    g = torch.Generator().manual_seed(0)
    A = euler_to_matrix(torch.rand(n_p, generator=g) * 360, torch.rand(n_p, generator=g) * 180,
                        torch.rand(n_p, generator=g) * 360)
    f = np.clip(1.2 - np.linspace(0, 1.5, N // 2 + 1), 0, 1)
    os.makedirs(d, exist_ok=True)
    return refinement_report(str(d), "test", "C1", N * APIX, APIX, A, A, torch.zeros(n_p, 2), np.random.rand(n_p),
                             np.ones(n_p, bool), [], fsc=dict(corrected=f, unmasked=f), resolution_a=8.0,
                             maps=maps, masks=masks, nomask=nomask, diameter_a=60.0, directional=False, **kw)


def test_masked_views_are_zero_outside_the_mask():
    v, mask = _map_and_mask()
    for (im, o), (im_m, o_m) in zip(plots3d.view_images(v, mask), plots3d.view_images(v, mask, masked=True)):
        assert o is not None and o.shape == im.shape and np.array_equal(o, o_m)
    secs = plots3d.view_images(v, mask, masked=True)[3:]
    for k, (im, o) in enumerate(secs):
        sec_mask = np.take(mask, N // 2, axis=k)
        assert np.array_equal(o, sec_mask)                             # the section's outline = the mask's section
        assert np.all(im[sec_mask == 0] == 0) and np.abs(im[sec_mask > 0.99]).sum() > 0
    for k, (im, o) in enumerate(plots3d.view_images(v, mask, masked=True)[:3]):
        assert np.array_equal(o, mask.max(k))                          # projections: the mask's projected extent
        assert np.all(im[o == 0] == 0)                                 # nothing projected from outside the mask
    plain = plots3d.view_images(v, mask)[3][0]
    assert np.abs(plain[np.take(mask, N // 2, axis=0) == 0]).sum() > 0     # the unmasked section keeps the solvent


def test_refinement_report_writes_both_files(tmp_path):
    v, mask = _map_and_mask()
    report = _report(tmp_path, [v * mask], [mask], nomask=[v])
    assert report["envelope_a"] == 60.0
    for f in ("map_views.png", "map_views_masked.png", "map_views.plot.json", "map_views_masked.plot.json"):
        assert os.path.exists(tmp_path / f), f
    plain = json.load(open(tmp_path / "map_views.plot.json", encoding="utf-8"))
    masked = json.load(open(tmp_path / "map_views_masked.plot.json", encoding="utf-8"))
    texts = " ".join(t.get("text", "") for t in plain["texts"])
    assert "before the solvent mask" in texts and "outline: the mask" in texts
    assert "in the mask" in " ".join(t.get("text", "") for t in masked["texts"])
    # outlines on every panel, projections included (figjson keeps contours as lines)
    assert sum(1 for p in plain["panels"] if p.get("lines") or p.get("segments")) == 6


def test_unmasked_map_comes_from_the_job_files(tmp_path):
    v, mask = _map_and_mask()
    write_mrc(str(tmp_path / "map_nomask.mrc"), v, APIX)
    out_ = lambda n: str(tmp_path / n)                                  # noqa: E731
    got, known = _unmasked_views(out_, [v * mask], False)
    assert np.allclose(got[0], v) and known                             # the job's map_nomask.mrc
    got, known = _unmasked_views(out_, [v * mask], False, nomask=[torch.as_tensor(2 * v)])
    assert np.allclose(got[0], 2 * v) and known                         # a given map first
    # nothing before masking kept: the map as written (not the unfiltered half maps' average), and said so
    got, known = _unmasked_views(lambda n: str(tmp_path / "none" / n), [v * mask], False)
    assert np.allclose(got[0], v * mask) and not known
    d = tmp_path / "written"
    _report(d, [v * mask], [mask])
    spec = json.load(open(d / "map_views.plot.json", encoding="utf-8"))
    assert "as written" in " ".join(t.get("text", "") for t in spec["texts"])


def test_the_particle_sphere_is_outlined_and_named(tmp_path):
    """map_nomask of a refinement is the map x the particle sphere: its edge is drawn (dashed) beside the mask's and
    the heading says the map is inside the particle sphere."""
    v, mask = _map_and_mask()
    sph = plots3d.sphere_volume(N, 13.0)
    assert plots3d.window_kind(v * sph) == "sphere" and plots3d.window_kind(v) is None
    cyl = np.broadcast_to(plots3d._disc(N, 10.0)[None], (N, N, N))
    assert plots3d.window_kind(v * cyl) == "cylinder"
    _report(tmp_path, [v * mask], [mask], nomask=[v * sph])
    spec = json.load(open(tmp_path / "map_views.plot.json", encoding="utf-8"))
    texts = " ".join(t.get("text", "") for t in spec["texts"])
    assert "before the solvent mask (inside the particle sphere)" in texts and "dashed" in texts
    assert all(len(p.get("segments") or []) >= 2 for p in spec["panels"])     # mask + sphere on every panel
    win = plots3d.window_images(v * sph)
    assert np.array_equal(win[3], (np.take(sph, N // 2, axis=0) > 0).astype(np.float32))
    assert np.array_equal(win[0], sph.max(0))


def test_projections_need_no_whole_float32_copy():
    v, mask = _map_and_mask()
    m16 = mask.astype(np.float16)
    for k in range(3):
        assert np.allclose(plots3d._project(v, k, m16), (v * m16.astype(np.float32)).sum(k), rtol=1e-4, atol=1e-3)
        assert np.array_equal(plots3d._project(m16, k, op="max"), m16.astype(np.float32).max(k))
    assert plots3d.is_sphere(plots3d.sphere_volume(N, 10.0).astype(np.float16))


def test_no_mask_writes_one_file_with_the_sphere(tmp_path):
    v, mask = _map_and_mask()
    for f in ("map_views_masked.png", "map_views_masked.plot.json"):   # an older run's file must not stay
        open(tmp_path / f, "w", encoding="utf-8").close()
    _report(tmp_path, [v], [None])
    assert os.path.exists(tmp_path / "map_views.png")
    assert not os.path.exists(tmp_path / "map_views_masked.png")
    assert not os.path.exists(tmp_path / "map_views_masked.plot.json")
    spec = json.load(open(tmp_path / "map_views.plot.json", encoding="utf-8"))
    assert "particle sphere" in " ".join(t.get("text", "") for t in spec["texts"])
    o = plots3d.view_images(v, None, sphere_px=10.0)[3][1]
    assert o is not None and o[N // 2, N // 2] == 1 and o[0, 0] == 0


def test_sphere_mask_is_named():
    g = np.arange(N, dtype=np.float32) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    sphere = np.clip((12 - r) / 3, 0, 1).astype(np.float32)
    _, ell = _map_and_mask()
    assert plots3d.is_sphere(sphere) and not plots3d.is_sphere(ell)
    assert "sphere" in plots3d._mask_note([sphere], None) and "sphere" not in plots3d._mask_note([ell], None)


def test_class_summary_pair(tmp_path):
    v, mask = _map_and_mask()
    v2, _ = _map_and_mask(seed=3)
    cls = np.arange(60) % 2
    _report(tmp_path, [v * mask, v2 * mask], [mask, mask], nomask=[v, v2], cls=cls, class_labels=["class 1", "class 2"], class_res=[8.0, 9.0])
    assert os.path.exists(tmp_path / "map_views.png") and os.path.exists(tmp_path / "map_views_masked.png")
    files = plots3d.class_summary_pair(str(tmp_path / "c" / "map_views.png"), [v, v2], ["a", "b"], [1, 2],
                                       [8.0, 9.0], "t", [None, None]) if os.makedirs(tmp_path / "c") is None else None
    assert files == [str(tmp_path / "c" / "map_views.png")]
    d = tmp_path / "s"
    os.makedirs(d)
    files = plots3d.class_summary_pair(str(d / "map_views.png"), [v, v2], ["a", "b"], [1, 2], [8.0, 9.0], "t",
                                       [None, None], sphere_px=10.0)
    spec = json.load(open(d / "map_views.plot.json", encoding="utf-8"))
    assert all(p.get("segments") for p in spec["panels"])               # the particle sphere without masks
    assert "particle sphere" in " ".join(t.get("text", "") for t in spec["texts"])


def test_refreshdiag_draws_both_again(tmp_path):
    from celeris import refreshdiag
    v, mask = _map_and_mask()
    root = tmp_path / "012_refine3d"
    os.makedirs(root / "maps")
    os.makedirs(root / "figures")
    for nm, a in (("map_nomask.mrc", v), ("map.mrc", v * mask), ("mask.mrc", mask)):
        write_mrc(str(root / "maps" / f"j012_{nm}"), a, APIX)
    open(root / "figures" / "j012_map_views.png", "wb").close()        # an older job's single figure

    def path_of(name):
        return str(root / ("maps" if name.endswith(".mrc") else "figures") / f"j012_{name}")
    job = SimpleNamespace(type="Refine3D", name="012_refine3d", path=str(root), prefix="j012_", params={},
                          status="finished", out=path_of, find=lambda n: path_of(n) if os.path.exists(path_of(n)) else None)
    files = refreshdiag.map_views(None, job, {}, log=lambda *a: None)
    assert [os.path.basename(f) for f in files] == ["j012_map_views.png", "j012_map_views_masked.png"]
    assert os.path.getsize(root / "figures" / "j012_map_views.png") > 0
    job.type = "ImportMap"                                              # other jobs' map views are their own
    assert refreshdiag.map_views(None, job, {}, log=lambda *a: None) is None


def test_refreshdiag_keeps_an_old_initial_model_figure(tmp_path):
    """An InitialModel of two models from before the class layout (map_1.mrc ..., no class files) keeps its own
    map views (abinitio's, every model): no one-map figure over it."""
    from celeris import refreshdiag
    v, mask = _map_and_mask()
    root = tmp_path / "014_initialmodel"
    os.makedirs(root / "maps")
    os.makedirs(root / "figures")
    for nm, a in (("map_1.mrc", v), ("map_2.mrc", v), ("map.mrc", v), ("map_nomask.mrc", v), ("mask.mrc", mask)):
        write_mrc(str(root / "maps" / f"j014_{nm}"), a, APIX)
    fig = root / "figures" / "j014_map_views.png"
    fig.write_bytes(b"old figure")

    def path_of(name):
        return str(root / ("maps" if name.endswith(".mrc") else "figures") / f"j014_{name}")
    job = SimpleNamespace(type="InitialModel", name="014_initialmodel", path=str(root), prefix="j014_",
                          params={"n_models": 2}, status="finished", out=path_of,
                          find=lambda n: path_of(n) if os.path.exists(path_of(n)) else None)
    assert refreshdiag.map_views(None, job, {}, log=lambda *a: None) is None
    assert fig.read_bytes() == b"old figure" and not (root / "figures" / "j014_map_views_masked.png").exists()
    job.params = {"n_models": 1}                                        # one model: abinitio's figure too
    assert refreshdiag.map_views(None, job, {}, log=lambda *a: None) is None


def _off_centre_mask():
    g = np.arange(N, dtype=np.float32) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(((x - 4) / 9.0) ** 2 + ((y + 3) / 6.0) ** 2 + ((z - 2) / 7.0) ** 2)
    return np.clip(1.5 - r, 0, 1).astype(np.float32)


def test_an_old_map_nomask_in_its_mask_is_shown_as_written(tmp_path):
    """Refinements of an earlier version wrote map_nomask.mrc as the map x the solvent mask: refreshdiag (and any caller)
    shows one figure, the map as written, never a 'before the solvent mask' heading nor a mask applied twice."""
    from celeris import refreshdiag
    v, _ = _map_and_mask()
    mask = _off_centre_mask()
    sph = plots3d.sphere_volume(N, 13.0)
    assert plots3d.masked_already(v * mask, mask)
    assert not plots3d.masked_already(v * sph, mask) and not plots3d.masked_already(v, mask)
    root = tmp_path / "021_refine3d"
    os.makedirs(root / "maps")
    os.makedirs(root / "figures")
    for nm, a in (("map_nomask.mrc", v * mask), ("map.mrc", v * mask), ("mask.mrc", mask)):
        write_mrc(str(root / "maps" / f"j021_{nm}"), a, APIX)
    for nm in ("map_views.png", "map_views_masked.png", "map_views_masked.plot.json"):
        open(root / "figures" / f"j021_{nm}", "wb").close()

    def path_of(name):
        return str(root / ("maps" if name.endswith(".mrc") else "figures") / f"j021_{name}")
    job = SimpleNamespace(type="Refine3D", name="021_refine3d", path=str(root), prefix="j021_", params={},
                          status="finished", out=path_of, find=lambda n: path_of(n) if os.path.exists(path_of(n)) else None)
    files = refreshdiag.map_views(None, job, {}, log=lambda *a: None)
    assert [os.path.basename(f) for f in files] == ["j021_map_views.png"]
    assert not os.path.exists(path_of("map_views_masked.png")) and not os.path.exists(path_of("map_views_masked.plot.json"))
    spec = json.load(open(path_of("map_views.plot.json"), encoding="utf-8"))
    texts = " ".join(t.get("text", "") for t in spec["texts"])
    assert "Map as written (masked; the map before masking was not kept)" in texts
    assert "before the solvent mask" not in texts and "dashed" not in texts
    # the same guard when a job's report reads such classNN_map_nomask.mrc / map_nomask.mrc files itself
    d = tmp_path / "cls"
    os.makedirs(d)
    for k in (1, 2):
        write_mrc(str(d / f"class{k:02d}_map_nomask.mrc"), v * mask, APIX)
    _report(d, [v * mask, v * mask], [mask, mask], cls=np.arange(60) % 2, class_labels=["class 1", "class 2"],
            class_res=[8.0, 9.0])
    assert os.path.exists(d / "map_views.png") and not os.path.exists(d / "map_views_masked.png")
    d = tmp_path / "one"
    os.makedirs(d)
    write_mrc(str(d / "map_nomask.mrc"), v * mask, APIX)
    _report(d, [v * mask], [mask])
    assert os.path.exists(d / "map_views.png") and not os.path.exists(d / "map_views_masked.png")
    texts = " ".join(t.get("text", "") for t in json.load(open(d / "map_views.plot.json", encoding="utf-8"))["texts"])
    assert "as written (masked;" in texts


def test_a_passed_map_before_masking_is_trusted(tmp_path):
    """A caller that passes nomask knows its map is not masked, even when the particle sphere it was cut to is the
    solvent mask too (the fsc_sphere fallback at diam_px = b - 8; a helical cylinder with z_percentage ~ 1): both
    figures, headed as the map before the solvent mask."""
    v, _ = _map_and_mask()
    sph = plots3d.sphere_volume(N, 13.0)
    assert plots3d.masked_already(v * sph, sph)                         # the guard alone would misfire here
    _report(tmp_path, [v * sph], [sph], nomask=[v * sph])
    assert os.path.exists(tmp_path / "map_views.png") and os.path.exists(tmp_path / "map_views_masked.png")
    texts = " ".join(t.get("text", "")
                     for t in json.load(open(tmp_path / "map_views.plot.json", encoding="utf-8"))["texts"])
    assert "before the solvent mask" in texts and "as written" not in texts
    d = tmp_path / "cls"
    _report(d, [v * sph, v * sph], [sph, sph], nomask=[v * sph, v * sph], cls=np.arange(60) % 2,
            class_labels=["class 1", "class 2"], class_res=[8.0, 9.0])
    assert os.path.exists(d / "map_views.png") and os.path.exists(d / "map_views_masked.png")


def test_zeros_inside_the_window_change_nothing():
    v, _ = _map_and_mask()
    sph = plots3d.sphere_volume(N, 13.0)
    w = v * sph
    w[N // 2, N // 2 - 2:N // 2 + 2, N // 2 - 2:N // 2 + 2] = 0                  # exact zeros inside the density
    w[N // 2 + 3, N // 2 + 1, N // 2] = 0
    assert plots3d.window_kind(w) == "sphere"
    sec = plots3d.window_images(w)[3]
    assert np.array_equal(sec, (np.take(sph, N // 2, axis=0) > 0).astype(np.float32))   # no loops round the holes
