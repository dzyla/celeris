# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template picking: an asymmetric object projected in random orientations into a noisy micrograph is found (recall),
the blob picker's peaks are unchanged by the refactor, and map projections cover the sphere."""
from typing import Any
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris import picking as pk


@pytest.mark.parametrize("shape,box,batch", [((71, 83), 16, 3), ((182, 207), 33, 2), ((65, 92), 32, 1)])
def test_tiled_template_correlation(shape, box, batch):
    """Odd/even templates, tile seams and periodic image edges agree with the full-image FFT oracle."""
    g = torch.Generator().manual_seed(14)
    img = torch.randn(shape, generator=g)
    t = torch.randn(5, box, box, generator=g)
    # Equal templates in different batches must keep the first one's index.
    t[-1] = t[0]
    h, w = shape
    kernels = torch.zeros(len(t), h, w)
    kernels[:, h // 2 - box // 2:h // 2 - box // 2 + box,
            w // 2 - box // 2:w // 2 - box // 2 + box] = t
    cc = torch.fft.irfft2(torch.fft.rfft2(img)[None] *
                         torch.fft.rfft2(torch.fft.ifftshift(kernels, dim=(-2, -1))).conj(), s=shape)
    expected, indices = cc.max(0)
    actual, picked = pk._template_match(img, t, batch=batch)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-5)    # (float32: FFT and matrix product round
    assert torch.equal(picked, indices)                                  # apart up to 5e-5 at box 33)
    fft, at = pk._template_match_fft(img, t, batch=batch), pk._template_match_at(img, t)
    torch.testing.assert_close(fft[0], expected, atol=5e-5, rtol=1e-5)
    assert torch.equal(fft[1], indices) and torch.equal(at[1], indices)


def test_tiled_template_small_memory_budget(monkeypatch):
    from celeris import engine
    monkeypatch.setattr(pk.gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(engine, "gpu_free", lambda d: 0)
    img = torch.randn(45, 57)
    t = torch.randn(3, 12, 12)
    # Even a budget below one FFT makes forward progress, one template/tile pair at a time.
    a, k = pk._template_match(img, t)
    monkeypatch.setattr(pk.gpu, "is_gpu", lambda d: False)
    b, j = pk._template_match_fft(img, t)                 # (the FFT tiles with a processor's budget)
    torch.testing.assert_close(a, b)
    assert torch.equal(k, j)


def test_scores_at_chosen_pixels_are_the_whole_map_s():
    """template_score_maps(at=) gives the whole map's values at the chosen pixels, edges included, -inf elsewhere."""
    g = torch.Generator().manual_seed(1)
    img, t = torch.randn(150, 190, generator=g), torch.randn(3, 24, 24, generator=g)
    at = torch.rand(150, 190, generator=g) < 0.03
    at[0, 0] = at[0, -1] = at[-1, 0] = at[-1, -1] = True
    kw = dict(img=img, wa=pk.WorkApix(5.0), diameter_a=80.0, templates=t, template_apix=5.0)
    whole, some = pk.template_score_maps(**kw), pk.template_score_maps(**kw, at=at)
    assert torch.allclose(some[0][at], whole[0][at], atol=2e-5)
    assert torch.isneginf(some[0][~at]).all()
    assert (some[4][at] == whole[4][at]).float().mean() > 0.99


@pytest.mark.parametrize("shape,b", [((150, 191), 24), ((40, 61), 33), ((130, 128), 34)])
def test_matrix_product_match_is_the_fourier_match(shape, b):
    """The whole map by one matrix product (a processor) and by FFT tiles (a GPU): the same scores and templates,
    the wrapped edges included."""
    g = torch.Generator().manual_seed(2)
    r = torch.arange(b) - b // 2
    img, t = torch.randn(*shape, generator=g), torch.randn(70, b, b, generator=g) * (r[:, None] ** 2 + r ** 2 <= 100)
    (a, i), (c, k) = pk._template_match_fft(img, t), pk._template_match_at(img, t)
    assert torch.allclose(a, c, atol=1e-4) and (i == k).float().mean() > 0.999



def _volume(b=40):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p, s in (((0, 0, 0), 5.0), ((9, 3, 0), 3.0), ((-4, -9, 4), 3.5), ((2, 6, -8), 3.0)):
        v += torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
    return v.numpy()


def test_template_pick_finds_projections():
    rng = np.random.default_rng(0)
    apix = 2.0
    vol = _volume()                                      # 80 A box, ~60 A object
    proj, pa = pk.templates_from_map(vol, apix, n_dirs=200)
    tmpl, ta = pk.templates_from_map(vol, apix, n_dirs=30)
    H, W = 1024, 1024
    mic = np.zeros((H, W), np.float32)
    pos = []
    for gy in range(80, H - 80, 110):
        for gx in range(80, W - 80, 110):
            y, x = gy + rng.integers(-15, 16), gx + rng.integers(-15, 16)
            im = proj[rng.integers(len(proj))]
            im = np.rot90(im, rng.integers(4)).copy()
            b = im.shape[0]
            mic[y - b // 2:y - b // 2 + b, x - b // 2:x - b // 2 + b] += im
            pos.append((x * apix, y * apix))
    pos = np.array(pos)
    mic = -mic / mic.std() + rng.normal(0, 3.0, mic.shape).astype(np.float32)        # dark protein, SNR ~ 0.1
    dev = gpu.default()
    m = torch.as_tensor(mic, device=dev)
    c = pk.template_candidates(m, apix, 60.0, tmpl, ta, dark=True)
    keep = pk.select(c, max_std=99, max_mean=99)
    _, found = pk.match(c.xy_a[keep], pos, 15.0)
    b = pk.blob_candidates(m, apix, 60.0, dark=True)
    _, found_b = pk.match(b.xy_a[pk.select(b, max_std=99, max_mean=99)], pos, 15.0)
    top = np.argsort(-c.score)[:len(pos)]                 # as many picks as particles: precision at that depth
    tp, _ = pk.match(c.xy_a[top], pos, 15.0)
    assert found.mean() > 0.9, (found.mean(), found_b.mean())
    assert tp.mean() > 0.8, tp.mean()
    assert c.template is not None and c.template.max() < len(tmpl)


def test_pick_positions_on_non_square_micrographs():
    """Each axis of the binned micrograph rounds to even pixels on its own: 2046 x 2880 at 2 A/px binned for a 200 A
    blob is 328 x 460 px, 12.476 A/px in y and 12.522 in x. Positions used y's for both: x was 0.37 % short, 21 A at
    the far edge. Disks on a grid are found where they are, along x as along y."""
    ny, nx, apix, diam = 2046, 2880, 2.0, 200.0
    g = np.array([(x, y) for x in np.arange(400, nx * apix - 400, 500) for y in np.arange(400, ny * apix - 400, 500)])
    ix = np.round(g / apix).astype(int)
    d = torch.zeros(ny, nx)
    d[ix[:, 1], ix[:, 0]] = 1
    yc, xc = (torch.arange(ny) - ny // 2).float()[:, None], (torch.arange(nx) - nx // 2).float()[None]
    disk = torch.sigmoid((diam / 2 / apix - torch.sqrt(xc ** 2 + yc ** 2)) / 1.5)
    mic = -torch.fft.irfft2(torch.fft.rfft2(d) * torch.fft.rfft2(torch.fft.ifftshift(disk)), s=(ny, nx))
    mic = mic + 0.3 * torch.randn(ny, nx, generator=torch.Generator().manual_seed(0))
    c = pk.blob_candidates(mic.to(gpu.default()), apix, diam)
    from scipy.spatial import cKDTree
    picks = c.xy_a[c.score > 0.3]
    dist, j = cKDTree(picks).query(ix * apix)
    assert (dist < diam / 2).all(), dist.max()
    err = picks[j] - ix * apix
    far = ix[:, 0] * apix > 0.8 * nx * apix
    assert np.abs(err[far]).max() < 4.0, err[far]          # was -19 .. -21 A in x
    _, wa = pk.prepare(torch.zeros(ny, nx), apix, diam)
    assert abs(float(wa) - apix * ny / 328) < 1e-9 and abs(wa.x - apix * nx / 460) < 1e-9
    # and back: positions in A to the binned image's pixels and again, each axis with its own pixel size
    xy = np.array([[5000.0, 3000.0]])
    assert np.allclose(pk.xy_to_a(pk.xy_to_px(xy, wa), wa), xy)
    assert np.allclose(pk.xy_to_px(xy, wa), [[5000.0 / wa.x, 3000.0 / float(wa)]])


def test_valid_bounds_padding():
    """Edge rows / columns filled by repeating the last real one (micrographs aligned elsewhere) are found; a micrograph
    without padding keeps its full extent."""
    rng = np.random.default_rng(1)
    img = rng.normal(size=(300, 400)).astype(np.float32)
    assert pk.valid_bounds(torch.from_numpy(img)) == (0, 400, 0, 300)
    img[:, :23] = img[:, 23:24]
    img[:, -11:] = img[:, -12:-11]
    img[:17] = img[17:18]
    assert pk.valid_bounds(torch.from_numpy(img)) == (23, 389, 17, 300)


def test_template_file(tmp_path):
    """Templates from an .mrcs outside the project: all images, or the chosen 1-based classes, at the file's pixel size."""
    import mrcfile
    from celeris import pipeline as pl
    imgs = np.random.default_rng(2).normal(size=(3, 32, 32)).astype(np.float32)
    f = str(tmp_path / "classes.mrcs")
    with mrcfile.new(f) as m:
        m.set_data(imgs)
        m.voxel_size = 3.5
    t, apix = pl.pick_templates(None, pl.PickSettings(100.0, template_file=f))
    assert t.shape == (3, 32, 32) and abs(apix - 3.5) < 1e-6
    t, _ = pl.pick_templates(None, pl.PickSettings(100.0, template_file=f, template_classes=(2,)))
    assert np.allclose(t[0], imgs[1])


def test_template_file_without_pixel_size_is_refused(tmp_path):
    """mrcfile writes voxel size 0 unless told: such a template_file was taken at 0 A/px and every template resized to
    8 px (a map: no projections), picking with garbage. Refused, saying why; so is a TemplateMatch template map."""
    import mrcfile
    import pytest
    from celeris import pipeline as pl
    from celeris import tm2d
    f = str(tmp_path / "classes.mrcs")
    with mrcfile.new(f) as m:
        m.set_data(np.random.default_rng(2).normal(size=(3, 32, 32)).astype(np.float32))
    with pytest.raises(ValueError, match="no pixel size"):
        pl.pick_templates(None, pl.PickSettings(100.0, template_file=f))
    v = str(tmp_path / "map.mrc")
    with mrcfile.new(v) as m:
        m.set_data(np.zeros((16, 16, 16), np.float32))

    class _P:
        def abs(self, p):
            return p
    with pytest.raises(ValueError, match="no pixel size"):
        tm2d.load_template(_P(), tm2d.TemplateMatchSettings(template_file=v))


def test_template_ctf_default_and_old_jobs():
    """CTF-filtered templates are the default for every Pick job, also one stored before the setting (no legacy
    level: an old job without the key gets the current default); a stored value is kept; the CTF filter is |CTF| with
    the sign picking flips by."""
    from celeris import pipeline as pl
    from celeris.engine import Optics
    from celeris.jobspec import settings_of
    assert pl.PickSettings(100.0).template_ctf is True
    assert pl.pick_settings_of(dict(diameter_a=100.0)).template_ctf is True
    assert pl.pick_settings_of(dict(diameter_a=100.0, settings_version=2)).template_ctf is True

    class _J:
        params = dict(diameter_a=100.0, settings_version=1)
    assert settings_of(_J(), pl.PickSettings).template_ctf is True
    assert pl.pick_settings_of(dict(diameter_a=100.0, template_ctf=True)).template_ctf is True
    assert pl.pick_settings_of(dict(diameter_a=100.0, settings_version=2, template_ctf=False)).template_ctf is False
    from celeris.jobspec import params_of
    stored = params_of(pl.PickSettings(100.0))          # what pick_job stores for a new job
    assert stored["settings_version"] >= 3 and stored["template_ctf"] is True
    assert pl.pick_settings_of(stored).template_ctf is True
    o = Optics(300.0, 2.7, 0.1)
    v = pk.ctf_value(64, 64, 2.0, 15000.0, 14000.0, 30.0, o, torch.device("cpu"))
    s = pk.ctf_sign(64, 64, 2.0, 15000.0, 14000.0, 30.0, o, torch.device("cpu"))
    assert torch.equal(torch.sign(v), s) and float(v.abs().max()) <= 1.0 + 1e-6


def test_template_ctf_picks():
    """With template_ctf the template picker still finds planted particles (the filter keeps the score's scale)."""
    from celeris.engine import Optics
    rng = np.random.default_rng(5)
    n, apix, d = 512, 2.0, 80.0
    yy, xx = np.mgrid[:n, :n]
    img = rng.normal(size=(n, n)).astype(np.float32) * 0.5
    pos = [(100, 120), (300, 330), (400, 90), (220, 420)]
    blob = lambda y, x: np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2 * (d / apix / 4) ** 2)))   # noqa: E731
    for y, x in pos:
        img -= 3 * blob(y, x)                       # dark particles
    t = np.exp(-(((np.mgrid[:48, :48] - 24) ** 2).sum(0)) / (2 * (d / apix / 4) ** 2)).astype(np.float32)[None]
    from celeris.preprocess import CTFFit
    c = pk.template_candidates(torch.from_numpy(img), apix, d, t, apix, ctf=CTFFit(8000.0, 8000.0, 0.0, 5.0, 0.0, {}),
                               optics=Optics(300.0, 2.7, 0.1), template_ctf=True)
    top = c.xy_a[np.argsort(-c.score)[:4]] / apix
    found = sum(any(np.hypot(px - x, py - y) < 6 for px, py in top) for y, x in pos)
    assert found >= 3


def _matched_stack(monkeypatch, img, wa, diameter_a, t, ctf_filter):
    """(the rotated templates before the |CTF| filter, the templates template_score_maps correlates with the
    micrograph), caught at pk._rotate2d and pk._template_match."""
    seen = {}
    rot, match = pk._rotate2d, pk._template_match

    def rotate(x, angles):
        seen["rotated"] = rot(x, angles)
        return seen["rotated"]

    def matched(image, templates, batch=96):
        seen["matched"] = templates.clone()
        return match(image, templates, batch)
    monkeypatch.setattr(pk, "_rotate2d", rotate)
    monkeypatch.setattr(pk, "_template_match", matched)
    out = pk.template_score_maps(img, pk.WorkApix(wa), diameter_a, t, wa, 30.0, 96, ctf_filter=ctf_filter)
    assert torch.isfinite(out[0]).all()
    monkeypatch.undo()
    return seen["rotated"], seen["matched"]


def test_template_ctf_after_rotation(monkeypatch):
    """The |CTF| filter is applied in the micrograph's frame, after the in-plane rotations: an astigmatic CTF stays
    fixed on the micrograph for every rotated copy. (1) An isotropic template: every rotated, filtered copy is the same
    (a filter applied before the rotations would turn its astigmatism with each copy). (2) An anisotropic template: the
    templates matched are the rotated ones times the micrograph's |CTF|, then windowed and normalised (a filter
    moved before the rotations fails both)."""
    from celeris.engine import Optics
    from celeris.preprocess import CTFFit
    rng = np.random.default_rng(3)
    img = torch.from_numpy(rng.normal(size=(128, 128)).astype(np.float32))
    wa, diam = 4.0, 80.0
    o = Optics(300.0, 2.7, 0.1)
    c = CTFFit(15000.0, 9000.0, 40.0, 5.0, 0.0, {})
    yy, xx = np.mgrid[:32, :32] - 16
    iso = np.exp(-(yy ** 2 + xx ** 2) / 30.0).astype(np.float32)[None]          # isotropic: all rotations equal
    _, m = _matched_stack(monkeypatch, img, wa, diam, iso, (c, o))
    assert len(m) == 12
    spread = (m - m[0]).flatten(1).norm(dim=1).max() / m[0].norm()
    assert spread < 0.15, float(spread)    # (measured 0.10; the filter before the rotations: 0.21)
    _, plain = _matched_stack(monkeypatch, img, wa, diam, iso, None)
    assert (m[0] - plain[0]).norm() / plain[0].norm() > 0.15    # (the filter is not a no-op here: 0.27)
    # (2) anisotropic: an off-centre elongated blob, so every rotated copy differs
    aniso = np.exp(-((yy - 3) ** 2 / 8.0 + (xx + 2) ** 2 / 60.0)).astype(np.float32)[None]
    rotated, m = _matched_stack(monkeypatch, img, wa, diam, aniso, (c, o))
    tb = rotated.shape[-1]
    ac = pk.ctf_value(tb, tb, wa, c.defocus_u, c.defocus_v, c.angle, o, rotated.device).abs()
    want = torch.fft.irfft2(torch.fft.rfft2(rotated) * ac, s=(tb, tb))
    r = (torch.arange(tb) - tb // 2).float() * wa
    win = ((r[:, None] ** 2 + r[None, :] ** 2) <= (0.6 * diam) ** 2).float()
    want = (want - (want * win).sum((1, 2), keepdim=True) / win.sum()) * win
    want = want / want.flatten(1).norm(dim=1)[:, None, None]
    torch.testing.assert_close(m, want, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("box", [24, 40])
def test_template_scores_ignore_a_constant_offset(box):
    """The normalised cross-correlation is offset-free: a constant added to the image leaves it. With a template box
    smaller than the correlation window (box x wa < 1.2 x diameter: 24 px x 4 A < 120 A) the local mean and variance
    were summed over the whole window but divided by the clipped template window's pixel count, so an offset of 3 made
    the variance negative (clamped) and the scores huge. Box 40 (window inside the box) is the control."""
    g = torch.Generator().manual_seed(3)
    img = torch.randn(128, 128, generator=g)
    t = torch.randn(1, box, box, generator=g)
    kw = dict(wa=4.0, diameter_a=100.0, templates=t.numpy(), template_apix=4.0, angle_step=360.0)
    a = pk.template_score_maps(img, **kw)[0]
    b = pk.template_score_maps(img + 3.0, **kw)[0]
    torch.testing.assert_close(b, a, atol=2e-3, rtol=1e-3)
    assert float(a.abs().max()) <= 1.0 + 1e-4


def test_template_cache_is_per_project_and_file(tmp_path):
    """pick_templates cached by (job id, file name, classes, ...) alone: a second project's Class2D of the same number,
    or a template file written again under the same name, gave the first one's templates."""
    import mrcfile
    from celeris import pipeline as pl
    from celeris.project import Project
    got = []
    for k in range(2):
        prj = Project(str(tmp_path / f"p{k}"))
        j = prj.new_job("Class2D", {})
        with mrcfile.new(j.out("classes.mrcs")) as f:
            f.set_data(np.full((2, 16, 16), k, np.float32))
            f.voxel_size = 4.0
        got.append(float(pl.pick_templates(prj, pl.PickSettings(100.0, templates=j.id))[0].mean()))
    assert got == [0.0, 1.0]
    f_ = str(tmp_path / "t.mrcs")
    for k in range(2):
        with mrcfile.new(f_, overwrite=True) as f:
            f.set_data(np.full((3 + k, 16, 16), k, np.float32))
            f.voxel_size = 4.0
        assert len(pl.pick_templates(None, pl.PickSettings(100.0, template_file=f_))[0]) == 3 + k


def test_template_cache_follows_a_job_run_again(tmp_path):
    """A Class2D run again under its number (new class averages in its classes.mrcs) gave a long-lived process the
    first run's templates: the cache key named the job, not its file. The file's identity is in the key."""
    import os
    import mrcfile
    from celeris import pipeline as pl
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Class2D", {})
    for k in range(2):
        with mrcfile.new(j.out("classes.mrcs"), overwrite=True) as f:
            f.set_data(np.full((2, 16, 16), k, np.float32))
            f.voxel_size = 4.0
        t = 1_700_000_000_000_000_000 + k * 10 ** 9
        os.utime(j.out("classes.mrcs"), ns=(t, t))
        assert float(pl.pick_templates(prj, pl.PickSettings(100.0, templates=j.id))[0].mean()) == float(k)


def test_extract_output_never_held_on_the_device_whole(monkeypatch):
    """picking.extract cut the windows in chunks but kept every particle in one tensor on the micrograph's device until
    the end (8,000 particles of 512 px: 8.4 GB on an 8 GB card, whatever the chunk). The particles go to host memory
    chunk by chunk: no device allocation holds them all."""
    from celeris import particleimage as pim
    g = np.random.default_rng(0)
    mic = torch.as_tensor(g.normal(size=(256, 256)).astype(np.float32), device=gpu.default())
    n = pim.CHUNK + 5
    xy = g.uniform(40, 200, (n, 2))
    batches = []
    real_empty, real_normalise = torch.empty, pim.normalise

    def empty(*shape, **kwargs):
        out = real_empty(*shape, **kwargs)
        if out.ndim and out.shape[0] == n:
            assert out.device.type == "cpu"
        return out

    def normalise(p: Any, *args: Any) -> torch.Tensor:
        batches.append(len(p))
        return real_normalise(p, *args)

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(pim, "normalise", normalise)
    out = pk.extract(mic, 1.0, xy, 32)
    assert isinstance(out, np.ndarray) and out.shape == (n, 32, 32) and np.isfinite(out).all()
    assert batches == [pim.CHUNK, 5]


def test_extract_refuses_an_odd_box():
    """picking.extract cut an even source window and Fourier-cropped it to an odd box without moving the centre
    convention: an impulse at the requested centre of box 33 landed on four pixels (16 / 17 in each axis). Every job
    asks for even boxes (pipeline_jobs.nice_box); an odd one is refused rather than cut half a pixel off."""
    import torch
    from celeris import picking as pk
    mic = torch.zeros(128, 128)
    with pytest.raises(ValueError, match="even"):
        pk.extract(mic, 1.0, np.array([[64.0, 64.0]]), 33)
    assert pk.extract(mic, 1.0, np.array([[64.0, 64.0]]), 32).shape == (1, 32, 32)


def test_upsampling_an_odd_template_keeps_every_row():
    """_resample enlarged a spectrum by copying h = b // 2 rows from each end: for an odd box (33) that left out row
    16, a cosine there lost half its amplitude (std 0.707 -> 0.354). An odd box has h + 1 non-negative rows and h
    negative ones; even boxes are unchanged."""
    import torch
    from celeris import picking as pk
    b = 33
    y = np.arange(b)[:, None] + np.zeros((1, b))
    img = torch.as_tensor(np.cos(2 * np.pi * 16 * y / b), dtype=torch.float32)[None]
    up = pk._resample(img, 1.0, 0.5)
    assert up.shape[-1] == 66 and abs(float(up.std()) - float(img.std())) < 0.02, (float(up.std()), float(img.std()))
    e = torch.as_tensor(np.random.default_rng(0).normal(size=(1, 32, 32)), dtype=torch.float32)
    F = torch.fft.rfft2(e, norm="forward")
    G = torch.zeros(1, 64, 33, dtype=F.dtype)
    G[:, :16, :17], G[:, -16:, :17] = F[:, :16], F[:, -16:]                          # the even rule, as before
    assert torch.allclose(pk._resample(e, 1.0, 0.5), torch.fft.irfft2(G, s=(64, 64), norm="forward"))
