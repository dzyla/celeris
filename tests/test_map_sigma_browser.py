# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A view spec's level {"sigma": k} draws the map at k times the standard deviation of its FILE (tests/test_map_sigma.py:
the header's sd), in the standalone view page - the Studio's scene code - in headless Chromium on SwiftShader: the
same level with dust shown or hidden and at another load size. Before, it was k times the rmsd of the shown cube's
8-bit values (here ~3 x the file's value, and different in each of the three payloads). Skipped without playwright."""
import os

import numpy as np
import pytest

from test_map_sigma import _masked_map


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_a_level_in_sd_is_in_the_map_files_standard_deviation(tmp_path):
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.maputil import write_mrc
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "maps"))
    v = _masked_map()
    write_mrc(os.path.join(prj.root, "maps", "m.mrc"), v, 1.1)
    sd, mean = float(v.astype(np.float64).std()), float(v.astype(np.float64).mean())
    base = rd.serve(prj.root)
    level = """async s => { await window.celerisView.apply(s); const w = window.celerisView.viewer, h = w.head;
        return {level: w.state.iso * (h.max - h.min) + h.min, sd: h.sd, shape: h.shape, crop: h.crop, box: h.box}; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 480, "height": 400})
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))
            got = []
            for extra in ({}, {"dust": False}, {"size": 96}):
                sp = {"version": 2, "objects": [dict({"map": {"path": "maps/m.mrc"}, "level": {"sigma": 4}}, **extra)],
                      "graphics": {"raytrace": "off"}}
                got.append(pg.evaluate(level, sp))
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    assert got[0]["crop"] < got[0]["box"]                        # (a tight cube: its own rmsd is not the file's)
    for g in got:
        assert g["sd"] == pytest.approx(sd, rel=1e-9), g
        assert g["level"] == pytest.approx(mean + 4 * sd, rel=2e-3), (g, sd)      # (the viewer's level is a float32 fraction)


@pytest.mark.skipif(not _chromium(), reason="needs playwright and its Chromium")
def test_sd_and_rms_levels_count_as_chimerax_does(tmp_path):
    """A map with a mean well above zero: {"sigma": 4} draws at the file's mean + 4 sd (ChimeraX's sdLevel; before: 4 sd
    from zero) and {"rms": 2} at 2 x its rms about zero (ChimeraX's rmsLevel; before: refused), in the Studio's scene
    code (the view page of a scene with objects)."""
    from playwright.sync_api import sync_playwright
    from celeris import render as rd
    from celeris.maputil import write_mrc
    from celeris.project import Project
    prj = Project(str(tmp_path / "p"))
    os.makedirs(os.path.join(prj.root, "maps"))
    v = _masked_map()
    v = (v + 0.5 * float(v.std())).astype(np.float32)               # (an offset: mean ~ 0.5 sd)
    write_mrc(os.path.join(prj.root, "maps", "m.mrc"), v, 1.1)
    d = v.astype(np.float64)
    sd, mean, rms = float(d.std()), float(d.mean()), float(np.sqrt((d * d).mean()))
    base = rd.serve(prj.root)
    level = """async s => { await window.celerisView.apply(s); const w = window.celerisView.viewer, h = w.head;
        return w.state.iso * (h.max - h.min) + h.min; }"""
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = b.new_page(viewport={"width": 480, "height": 400})
            pg.set_default_timeout(240000)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(rd._page_url(base, prj.root, bare=True))
            got = [pg.evaluate(level, {"version": 2, "objects": [{"map": {"path": "maps/m.mrc"}, "level": L}],
                                       "graphics": {"raytrace": "off"}}) for L in ({"sigma": 4}, {"rms": 2})]
            b.close()
    finally:
        rd.close()
    assert not errs, errs
    assert mean > 0.4 * sd
    assert got[0] == pytest.approx(mean + 4 * sd, rel=3e-3), (got, mean, sd)
    assert got[1] == pytest.approx(2 * rms, rel=3e-3), (got, rms)
