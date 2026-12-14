# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Extract form's box (web/extractbox.js, run with node) is the box the job uses (pipeline.box_numbers): boxes in
pixels only (raw box in micrograph pixels, saved box after Fourier cropping); the CTF spread it draws, and the image
of a point through the CTF (jobview.psf_image) against the ray picture: frequency 1 / d lands wavelength x defocus / d
from the point."""
import itertools
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from celeris import jobview as jv
from celeris import pipeline as pl
from celeris import picking as pk

JS = os.path.join(os.path.dirname(pl.__file__), "web", "extractbox.js")
NODE = shutil.which("node")
RUN = """
const X = require(process.argv[1]);
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = cases.map(([s, m]) => { try { return X.numbers(s, m); } catch (e) { return {error: e.message}; } });
process.stdout.write(JSON.stringify({nice: X.NICE, out}));
"""


def _cases():
    inputs = [dict(mic_apix=0.885, wavelength=0.019687, pick_diameter=150.0),
              dict(mic_apix=1.315, wavelength=0.025079, pick_diameter=0.0),
              dict(mic_apix=1.232, wavelength=0.019687, pick_diameter=130.0),
              dict(mic_apix=0.5 * 1.66, wavelength=0.019687, pick_diameter=173.0),
              dict(mic_apix=0.415, wavelength=0.019687, pick_diameter=400.0),
              dict(mic_apix=0.4, wavelength=0.019687, pick_diameter=50.0, box_defocus_a=14000.0),
              dict(mic_apix=1.07, wavelength=0.019687, pick_diameter=150.0, box_defocus_a=9000.0)]
    grid = itertools.product([0.0, 150.0, 173.3, 60.0, 700.0], [0, 64, 127, 150, 240, 256, 300, 1000, 2000],
                             [0, 32, 80, 97, 120, 128, 256, 300, 1500], [5.0, 3.0, 8.0])
    for m in inputs:
        for p, raw, out, res in grid:
            yield dict(particle_a=p, raw_box=raw, box_px=out, box_res_a=res), m


def _py(s, m):
    try:
        return pl.box_numbers(pl.ExtractSettings(**s), **m)
    except ValueError as e:
        return dict(error=str(e))


@pytest.mark.skipif(NODE is None, reason="needs node to run the page's script")
def test_form_box_is_the_job_box():
    cases = list(_cases())
    r = subprocess.run([NODE, "-e", RUN, JS], input=json.dumps([[s, m] for s, m in cases]), capture_output=True,
                       text=True, check=True, encoding="utf-8")
    js = json.loads(r.stdout)
    assert js["nice"] == pk.NICE
    n_box = n_err = 0
    for (s, m), j in zip(cases, js["out"]):
        p = _py(s, m)
        assert ("error" in p) == ("error" in j), (s, m, p, j)
        if "error" in p or not p:
            n_err += "error" in p
            assert "error" in p or j == {}, (s, m, p, j)
            continue
        n_box += 1
        for k in ("src_box", "box", "out_apix", "box_a_used", "particle_a"):     # exact: the same arithmetic
            assert j[k] == p[k], (k, s, m, p, j)
    assert n_box > 1000 and n_err > 0


def test_box_rules():
    m = dict(mic_apix=0.885, wavelength=0.019687, pick_diameter=150.0)
    b = lambda **k: pl.box_numbers(pl.ExtractSettings(**k), **m)
    auto = b()                                  # particle 1.3 x 150 A, automatic raw box at the micrograph's pixels
    assert auto["particle_a"] == pytest.approx(195.0) and auto["src_box"] in pk.NICE and auto["box"] == auto["src_box"]
    assert auto["box_a_used"] >= 1.5 * 195 and auto["out_apix"] == 0.885
    assert auto["src_box"] == pk.suggest_box(pk.box_for(195.0, pl.BOX_DEFOCUS_A, 5.0, 0.019687), 0.885)
    # the raw box in micrograph px, the saved box after Fourier cropping: the pixel size follows
    r = b(raw_box=256, box_px=128)
    assert (r["src_box"], r["box"]) == (256, 128) and r["out_apix"] == pytest.approx(1.77) and r["box_a_used"] == 226.6
    assert pk.source_box(r["box"], 0.885, r["out_apix"]) == 256           # what picking.extract then cuts
    assert pk.binned_apix(r["box"], 0.885, r["out_apix"]) == pytest.approx(r["out_apix"], rel=1e-12)
    # FFT-friendly sizes: both moved to the nearest even 2^a 3^b 5^c; the saved box never above the raw box
    r = b(raw_box=245, box_px=127)
    assert (r["src_box"], r["box"]) == (240, 128)
    assert b(raw_box=200, box_px=300)["box"] == 200
    assert b(raw_box=200)["box"] == 200 and b(raw_box=200)["out_apix"] == 0.885
    # no particle size and no raw box: nothing yet; a raw box alone is enough
    nothing = dict(mic_apix=1.0, wavelength=0.0197, pick_diameter=0.0)
    assert pl.box_numbers(pl.ExtractSettings(), **nothing) == {}
    assert pl.box_numbers(pl.ExtractSettings(raw_box=128), **nothing)["box"] == 128
    with pytest.raises(ValueError, match="raw box"):          # an automatic box over 1024 px
        pl.box_numbers(pl.ExtractSettings(particle_a=900.0), mic_apix=0.4, wavelength=0.0197)


def test_legacy_settings():
    """Version-1 settings (box_a / particle_apix in A) as pixel boxes: a fixed box keeps its raw and saved size."""
    m = dict(mic_apix=1.232, wavelength=0.019687, pick_diameter=130.0)
    raw, out = pl._legacy_box(dict(particle_a=170.0, particle_apix=3.7), **m)
    assert out == 80 and raw == pk.source_box(80, 1.232, 3.7) == 242
    raw, out = pl._legacy_box(dict(particle_a=170.0, box_a=295.68), **m)
    assert raw == out == 240
    assert pl._legacy_box(dict(), mic_apix=1.0, wavelength=0.0197, pick_diameter=0.0) is None


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_ctf_spread_matches_box_for():
    """The CTF spread the Extract page draws (XBox.spreadTable) uses picking.box_for's spread: a resolution is kept
    in the box picking.box_for gives for it, and cut in a smaller one."""
    run = """
const X = require(process.argv[1]);
const o = JSON.parse(require('fs').readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(X.spreadTable(o)));
"""
    wl, P, df = 0.019687, 170.0, 20000.0
    box = pk.box_for(P, df, 4.0, wl)
    for b, want in ((box + 1.0, "all"), (box - 1.0, "cut")):
        o = dict(wl=wl, dfMed=df, dfMax=df, particle=P, box=b, nyq=2.4)
        r = subprocess.run([NODE, "-e", run, JS], input=json.dumps(o), capture_output=True, text=True, check=True, encoding="utf-8")
        four = next(x for x in json.loads(r.stdout) if x["d"] == 4)
        assert four["keep"] == want and abs(four["rMed"] - wl * df / 4.0) < 1e-6


def _radial(img, cx, cy):
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    ri = np.round(r).astype(int)
    return np.bincount(ri.ravel(), (img ** 2).ravel())        # the energy of each ring of the image


@pytest.mark.parametrize("d,df,apix", [(4.0, 20000.0, 1.0), (8.0, 30000.0, 1.232), (3.0, 15000.0, 0.885)])
def test_point_spread_ring_radius(d, df, apix):
    """The image of a point through only the frequencies near 1 / d is a ring of radius wavelength x defocus / d
    (Cs 0): jobview.psf_image puts the signal where the ray picture (and the box view's rings) say, at the
    micrograph pixel size, around the point (here off-centre, as the point at the particle's edge)."""
    wl, n = 0.019687, 400
    k0 = 1.0 / d
    off = (37.0, -11.0)
    img = jv.psf_image(wl, df, 0.0, 0.07, apix, n, d, offset_px=off, band=(0.9 * k0, 1.1 * k0))
    e = _radial(img, n / 2 + off[0], n / 2 + off[1])
    want = wl * df / d / apix                                 # px
    assert want < n / 2 - abs(off[0]) - 5
    got = int(np.argmax(e[3:int(n / 2 - abs(off[0]))])) + 3
    assert abs(got - want) <= max(3.0, 0.05 * want), (got, want)
    # the band-limited point spread (all frequencies to 1 / d) stays within that radius: little signal beyond it
    full = jv.psf_image(wl, df, 0.0, 0.07, apix, n, d, offset_px=off)
    ef = _radial(full, n / 2 + off[0], n / 2 + off[1])
    inside, beyond = ef[int(0.3 * want):int(0.95 * want)].mean(), ef[int(1.15 * want):int(min(1.5 * want, n / 2 - 40))].mean()
    assert np.isfinite(inside) and inside > 0
    assert beyond < 0.05 * inside, (inside, beyond)


def test_point_spread_not_aliased():
    """The drawn point spread is band-limited to what its pixels resolve: no energy at the image's Nyquist."""
    n = 360
    img = jv.psf_image(0.019687, 30000.0, 2.7, 0.1, 1.232, n, 2.5 * 1.232)      # to 2.5 px a period
    win = np.hanning(n)[:, None] * np.hanning(n)[None]
    F = np.abs(np.fft.fftshift(np.fft.fft2(img * win)))
    yy, xx = np.indices(F.shape) - n // 2
    r = np.hypot(xx, yy) / n                                  # cycles per pixel
    assert F[r > 0.42].sum() < 1e-5 * F.sum()
    assert math.isfinite(float(img.sum()))


def test_template_match_diameter_is_the_particle_size(tmp_path):
    """TemplateMatch measures the particle's longest dimension (202.5 A for beta-gal): Extract took 1.3 x it as the
    particle size again (263 A, a 510 A / 576 px box)."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", dict(apix=0.885, bin=1, kv=200, cs_mm=1.4, amp_contrast=0.1), [], "mc")
    tm = p.new_job("TemplateMatch", dict(micrographs=mc.id, diameter_a=202.5), [mc], "tm")
    pkb = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0), [mc], "blob")
    b = pl.extract_box(p, tm, pl.ExtractSettings())
    assert b["particle_a"] == pytest.approx(202.5) and b["src_box"] == 480          # 425 A, not 576 px
    assert pl.extract_box(p, pkb, pl.ExtractSettings())["particle_a"] == pytest.approx(195.0)


def test_particle_size_of_an_extract_made_before_its_pick_size(tmp_path):
    """An Extract made while its Pick job waited for a size keeps particle_a 0 (= 1.3 x the Pick diameter set later):
    its particle size and the Class2D mask read from it were 0 (a Live 2D round: ZeroDivisionError in _iter_settings)."""
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", dict(apix=1.07, bin=1, kv=300, cs_mm=2.7, amp_contrast=0.1), [], "mc")
    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=0.0), [mc], "blob")
    ex = p.new_job("Extract", dict(micrographs=mc.id, picks=pick.id, particle_a=0.0, box_a_used=342.4), [mc, pick], "x")
    assert pl.particle_size(p, ex) == 0.0
    p.update_params(pick, diameter_a=180.0)
    assert pl.particle_size(p, ex) == pytest.approx(234.0)
    p.update_params(ex, particle_a=250.0)
    assert pl.particle_size(p, ex) == pytest.approx(250.0)


def test_speed_mode_warning():
    """MotionCtf's laptop / screen modes (and a Polish of their movies) warn that they are not for the best map."""
    from celeris.pipeline import fast_mode_warning
    assert fast_mode_warning("default") == "" and fast_mode_warning(None) == ""
    for m in ("laptop", "screen"):
        w = fast_mode_warning(m)
        assert "speed mode" in w and "Default" in w and "best map" in w
    assert "whole-frame" in fast_mode_warning("screen") and "whole-frame" not in fast_mode_warning("laptop")



def _mics(p, mc, defoci, start=1000, meta=None):
    """Micrographs of MotionCtf mc at these defoci (A; u = d + 300, v = d - 300; None: not fitted)."""
    import json
    with p._db() as c:
        for i, d in enumerate(defoci):
            c.execute("INSERT INTO movies (id, path, stem) VALUES (?, ?, ?)", (start + i, f"/m{start + i}.tif",
                                                                              f"m{start + i}"))
            c.execute("INSERT INTO micrographs (job_id, movie_id, path, apix, defocus_u, defocus_v, meta) VALUES "
                      "(?, ?, ?, ?, ?, ?, ?)", (mc.id, start + i, f"m{start + i}.mrc", 0.4,
                                                None if d is None else d + 300.0, None if d is None else d - 300.0,
                                                json.dumps(meta) if meta else None))


def _prj(tmp_path, running=False):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    mc = p.new_job("MotionCtf", dict(apix=0.4, bin=1, kv=300, cs_mm=2.7, amp_contrast=0.1), [], "mc")
    if running:
        p.set_status(mc, "running")
    pick = p.new_job("Pick", dict(micrographs=mc.id, diameter_a=50.0), [mc], "blob")
    return p, mc, pick


def test_box_from_the_measured_defocus(tmp_path):
    """The automatic box holds the CTF spread at the 90th percentile of the micrographs' larger defocus (max of u, v;
    failed fits and unfitted rows left out; at most the nominal 2 um) once BOX_DEFOCUS_MIN_MICS are fitted: a 65 A
    particle at 0.4 A/px drops from 576 px (nominal) to 512 px at 1.65 um; a box 1.5 x the particle sets is unchanged."""
    import numpy as np
    p, mc, pick = _prj(tmp_path)
    nominal = pl.extract_box(p, pick, pl.ExtractSettings())
    assert nominal["src_box"] == 576                                  # 65 + 2 x 0.0197 x 20,000 / 5 = 223 A
    n = pl.BOX_DEFOCUS_MIN_MICS
    assert n >= 30
    _mics(p, mc, [8000.0] * (n - 1))
    assert pl.measured_box_defocus(p, mc) is None                      # (one too few: the nominal box)
    assert pl.extract_box(p, pick, pl.ExtractSettings())["src_box"] == 576
    _mics(p, mc, [None, float("nan")], start=3000)                     # not fitted: not counted
    _mics(p, mc, [5000.0] * 5, start=4000, meta=dict(ctf_failed=True))  # failed fits: not counted
    assert pl.measured_box_defocus(p, mc) is None
    _mics(p, mc, [16200.0] * 4, start=5000)                            # (the cache follows the catalog)
    dz = pl.measured_box_defocus(p, mc)
    assert dz == pytest.approx(np.percentile([8300.0] * (n - 1) + [16500.0] * 4, 90))
    assert pl.box_numbers(pl.ExtractSettings(65.0), 0.4, 0.019687, 50.0, 16500.0)["src_box"] == 512
    b = pl.extract_box(p, pick, pl.ExtractSettings())
    want = pk.box_for(65.0, dz, 5.0, pl.box_inputs(p, pick)["wavelength"])
    assert b["src_box"] == next(x for x in pl.EVEN_BOXES if x >= math.ceil(want / 0.4)) and b["src_box"] < 576, b
    wl = pl.box_inputs(p, pick)["wavelength"]                         # 1.5 x the particle sets a 338 A one's box
    assert pl.box_numbers(pl.ExtractSettings(), 1.0, wl, 260.0, box_defocus_a=dz) == \
        pl.box_numbers(pl.ExtractSettings(), 1.0, wl, 260.0)
    assert "box_defocus_a" not in pl.box_inputs(p, pick, defocus=False)
    mc2 = p.new_job("MotionCtf", dict(apix=0.4, bin=1, kv=300, cs_mm=2.7, amp_contrast=0.1), [], "mc2")
    _mics(p, mc2, [30000.0] * n, start=6000)
    assert pl.measured_box_defocus(p, mc2) == pl.BOX_DEFOCUS_A        # (never more than the nominal 2 um)


def test_extract_box_fixed_when_made(tmp_path):
    """An Extract made while its MotionCtf runs (a Live session) has its box at once - the nominal one while fewer
    than BOX_DEFOCUS_MIN_MICS micrographs are fitted (3 early ones at 0.8 um do not set a 360 px box) - in its params
    and its label; starting it (ensure_box) keeps that box when the measured defocus arrives later."""
    p, mc, pick = _prj(tmp_path, running=True)
    _mics(p, mc, [8000.0] * 3)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings())
    assert ex.params["box"] == ex.params["src_box"] == 576 and "576px" in ex.label
    _mics(p, mc, [12000.0] * 40, start=2000)
    assert pl.ensure_box(p, ex).params["src_box"] == 576
    assert pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(), label="later").params["src_box"] < 576
    fixed = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(raw_box=400), label="fixed")
    assert fixed.params["src_box"] == 400


def test_version1_extract_settings_with_measured_defocus(tmp_path):
    """A version-1 Extract job (box_a, particle_apix) converts with the micrographs' defocus measured (_legacy_box
    gets only its own arguments)."""
    p, mc, pick = _prj(tmp_path)
    _mics(p, mc, [12000.0] * 40)
    old = p.new_job("Extract", dict(picks=pick.id, micrographs=mc.id, particle_a=65.0, box_a=200.0,
                                    particle_apix=0.8), [pick], "old")
    s = pl.extract_settings(p, old)
    assert s.raw_box > 0 and s.box_px > 0


def test_mcp_extract_tools_report_the_box(tmp_path, monkeypatch):
    """MCP pick_particles / extract_particles on a MotionCtf still running answer with the box (a box left unset
    raised KeyError 'box' after the jobs were made, and an agent retrying started the chain again)."""
    import json
    m = pytest.importorskip("celeris.mcp_server")
    p, mc, pick = _prj(tmp_path, running=True)
    monkeypatch.setattr(m, "_project", p)
    monkeypatch.setattr(m, "_background", lambda prj, jobs, movie_ids=None: None)
    out = json.loads(m.extract_particles(pick.name, 65.0))
    assert out["box"] == 576 and out["raw_box"] == 576
    out = json.loads(m.pick_particles(mc.name, 50.0))
    assert out["box"] == 576 and len(out["jobs"]) == 2


def test_live_successor_keeps_the_first_box(tmp_path):
    """A Live re-extraction on picks of the same size (_extract_overrides) keeps the old Extract job's boxes, though
    the measured defocus now gives another automatic one: 2D classes started on the old particles stay valid."""
    from celeris import livesession as ls
    p, mc, pick = _prj(tmp_path, running=True)
    ex = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(box_px=288))
    assert (ex.params["src_box"], ex.params["box"]) == (576, 288)
    _mics(p, mc, [12000.0] * 40)
    assert pl.extract_box(p, pick, pl.ExtractSettings(box_px=288))["src_box"] < 576
    over = ls._extract_overrides(p, ex, p.job(pick.id))
    assert over["raw_box"] == 576 and over["box_px"] == 288
    ex2 = pl.extract_job(p, p.job(pick.id), pl.ExtractSettings(**{k: v for k, v in over.items()
                                                                  if k in ("raw_box", "box_px")}), label="again")
    assert (ex2.params["src_box"], ex2.params["box"]) == (576, 288)


def test_preview_keeps_the_boxes_when_the_picks_are_not_on_disk(tmp_path, monkeypatch):
    """The Extract form's preview of picks whose tables / micrographs are not on disk (purged, a project copied
    without its data folder): the boxes as always - they come from the catalog - and images_error saying why there
    are no particle pictures, not a 404 for the whole preview (the dashboard sweep's synthetic project)."""
    from celeris import pipeline as pl

    def gone(*a, **k):
        raise FileNotFoundError(2, "No such file", "/prj/data/002/picks/m1000.npz")
    p, mc, pick = _prj(tmp_path)
    _mics(p, mc, [15000.0] * 3)
    monkeypatch.setattr("celeris.jobview._sample", gone)
    pv = pl.extract_preview(p, pick, pl.ExtractSettings(particle_a=65.0))
    assert pv["box"] > 0 and pv["src_box"] > 0 and not pv["box_error"]
    assert "m1000.npz" in pv["images_error"] and not pv.get("crops") and "average" not in pv
