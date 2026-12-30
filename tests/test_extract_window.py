# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An Extract job cuts the window its src_box states, also from micrographs whose recorded pixel size is just below
the nominal one (CPU, ~10 s). A frame whose rows / (2 x bin) is not whole is binned to the next even size
(preprocess.binned_shape: 3838 rows at bin 2 -> 1920) and its micrograph records apix x NY / ny = 1.99896 for the
nominal 2.0 the job's boxes are made from; the window was derived again from that pixel with a ceiling and came out
2 px larger than src_box, so binned particles were 2 / src_box larger in pixel size than their table's out_apix.

    CELERIS_DEVICE=cpu pytest -q tests/test_extract_window.py
"""
import numpy as np
import pytest

from celeris import gpu
from celeris import pipeline as pl
from celeris import pipeline_movie as pm
from celeris import preprocess as pp
from celeris.project import Project

needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")
MOVIE_APIX, BIN, FRAME = 1.0, 2, (3838, 3710)           # rows / 4 = 959.5: binned to 1920 x 1856
SEP_A = 200.0                                           # two points this far apart, the pick midway


@pytest.fixture(autouse=True)
def _fresh_caches():
    caches = (pm._mem, pm._ahead, pm._rc_cache, pm._mem_picks, pm._pick_writes)
    for c in caches:
        c.clear()
    yield
    for c in caches:
        c.clear()


def _chain(tmp_path, raw_box, box_px):
    ny, nx = pp.binned_shape(*FRAME, BIN)
    apix = MOVIE_APIX * FRAME[0] / ny                    # as motion_correct records it
    assert (ny, nx) == (1920, 1856) and apix < MOVIE_APIX * BIN
    f = tmp_path / "m0.tif"
    f.write_bytes(b"x" * 64)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=MOVIE_APIX, bin=BIN, dose_total=40, figures="none"))
    m = int(prj.movies()["id"][0])
    centre = np.array([[900.0, 1100.0]])                 # A
    yy, xx = np.meshgrid(np.arange(ny) * apix, np.arange(nx) * apix, indexing="ij")
    img = np.zeros((ny, nx), np.float32)
    for dx in (-SEP_A / 2, SEP_A / 2):
        img += np.exp(-((xx - centre[0, 0] - dx) ** 2 + (yy - centre[0, 1]) ** 2) / (2 * 10.0 ** 2)).astype(np.float32)
    img += 1e-3 * np.random.default_rng(0).standard_normal(img.shape).astype(np.float32)
    path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
    prj.write_mrc(path, img, apix, "float32")
    prj.add_micrograph(mc, m, path, apix, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=150.0, dark=False, figures="none", region_filter=False))
    prj.add_picks(pk, m, dict(xy_a=centre, score=np.ones(1), local_std=np.ones(1)), np.ones(1, bool), 0.0)
    pl.finish(prj, pk)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=150.0, raw_box=raw_box, box_px=box_px, junk_mask="off"))
    return prj, pl.ensure_box(prj, ex), m, apix


def _separation_px(im):
    """Distance (px) between the two points on the box's middle row: each a Gaussian, its centre from the parabola
    through the logarithm of the 7 samples around its maximum."""
    b = im.shape[-1]
    row = im[b // 2]

    def centre(lo, hi):
        j = lo + int(np.argmax(row[lo:hi]))
        c = np.polyfit(np.arange(-3, 4), np.log(np.clip(row[j - 3:j + 4], 1e-9, None)), 2)
        return j - c[1] / (2 * c[0])
    return centre(b // 2, b) - centre(0, b // 2)


@needs_device
@pytest.mark.parametrize("raw_box,box_px", [(256, 128), (384, 256), (256, 0)])
def test_extract_cuts_its_src_box_from_a_micrograph_just_under_the_nominal_pixel(tmp_path, raw_box, box_px):
    prj, ex, m, apix = _chain(tmp_path, raw_box, box_px)
    p = ex.params
    assert p["src_box"] == raw_box and abs(p["out_apix"] - raw_box * MOVIE_APIX * BIN / p["box"]) < 1e-9
    got = {}

    def capture(job, movie_id, xy, imgs, out_apix, **k):
        got.update(imgs=np.asarray(imgs), apix=float(out_apix))
    prj.add_particles = capture
    assert pm.process_movie_extract(prj, ex, m)["particles"] == 1
    assert got["imgs"].shape == (1, p["box"], p["box"])
    measured = _separation_px(got["imgs"][0]) * got["apix"]
    # the stored pixel size is the nominal one: the recorded pixel is 0.05 % under it, the 2 px window was 0.3 - 0.7 %
    assert abs(measured / SEP_A - 1) < 2e-3, f"{SEP_A} A apart reads {measured:.2f} A at the table's {got['apix']:.4f} A/px"


def test_extract_window_keeps_another_pixel_size_and_old_jobs():
    p = dict(src_box=256, box=128, out_apix=4.0)
    assert pm.extract_window(p, 2.0) == 256 and pm.extract_window(p, 1.99896) == 256
    assert pm.extract_window(p, 1.0) is None                   # a micrograph of another pixel size: from out_apix
    assert pm.extract_window(dict(box=128, out_apix=4.0), 2.0) is None     # no src_box recorded
