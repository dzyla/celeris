# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoAlign's rejection rounds (reject_tilts auto) on a whole job, CPU: when a later round's largest jump is larger than
an earlier one's, the earlier alignment is kept and the tilts left out for jumps after it come back - but never a tilt
left out because it shows another area (coverage) or matches none of its neighbours: it keeps the kept round's
alignment and stays disabled (a gap in the tilts makes the neighbours' jumps larger, so a round without such a tilt
often reads a larger largest jump than the round with it)."""
import mrcfile
import numpy as np
import pytest

from celeris import tomo_align as ta
from celeris import tomojobs
from celeris.project import Project
from celeris.tomo_io import TiltSeriesSet

from tomo_sim import phantom, tilt_series

APIX = 10.0
TILTS = np.arange(-45, 46, 5.0)


@pytest.fixture(scope="module")
def motion(tmp_path_factory):
    """One TomoMotionCtf job both tests align (each test its own TomoAlign)."""
    return _project(tmp_path_factory.mktemp("reject_rounds"))


def _project(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "mdoc").mkdir()
    vol, _ = phantom((40, 160, 160), n_beads=16, n_blobs=100, seed=0)
    order = np.argsort(np.abs(TILTS), kind="stable")
    tilts = TILTS[order]
    ims, _ = tilt_series(vol, APIX, tilts, 85.0, np.zeros((len(tilts), 2)), (180, 180), noise=0.5)
    names = []
    for i, (a, im) in enumerate(zip(tilts, ims)):
        f = tmp_path / "frames" / f"TS_r_{i:03d}_{a:.1f}.mrc"
        with mrcfile.new(str(f)) as m:
            m.set_data(im[None].astype(np.float32))
            m.voxel_size = APIX
        names.append(str(f))
    lines = ["PixelSpacing = 10.0", "", "[T =     Tilt axis angle = 85.0, binning = 1]", ""]
    for z, (a, f) in enumerate(zip(tilts, names)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {a}", "ExposureDose = 3.0", f"SubFramePath = {f}",
                  "NumSubFrames = 1", ""]
    (tmp_path / "mdoc" / "TS_r.mdoc").write_text("\n".join(lines), encoding="utf-8")
    P = Project(str(tmp_path / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(mdoc=str(tmp_path / "mdoc") + "/", apix=APIX))
    j2 = tomojobs.new_job(P, "TomoMotionCtf", dict(tilts=j1.id), dict(ctf="none", measure_gradient=False))
    reg["TomoMotionCtf"].run(P, j2)
    return P, reg, j2


def _rounds(monkeypatch, first_why, maxima):
    """Round 0 leaves out the +20 deg tilt for `first_why`; each round's largest jump is maxima[round]."""
    real_rc, real_tj = ta.reject_candidates, ta.tilt_jumps
    calls = {"rc": 0, "tj": 0}

    def rc(tilt_deg, jump_a, coverage, unlinked, s, ref=None):
        calls["rc"] += 1
        if calls["rc"] == 1:
            return {int(np.flatnonzero(np.isclose(tilt_deg, 20.0))[0]): first_why}
        return {}

    def tj(*a, **k):
        out = real_tj(*a, **k)
        m = maxima[min(calls["tj"], len(maxima) - 1)]
        calls["tj"] += 1
        out["jump_a"] = np.minimum(np.nan_to_num(out["jump_a"]), m - 1.0)
        out["jump_a"][0] = m
        out["max_a"] = float(m)
        return out
    monkeypatch.setattr(ta, "reject_candidates", rc)
    monkeypatch.setattr(ta, "tilt_jumps", tj)
    return real_rc


def _enabled_20(P, j):
    ts = TiltSeriesSet.load(P, j)
    k = np.flatnonzero(np.isclose(ts.tilts["tilt_deg"], 20.0))[0]
    return bool(ts.tilts["enabled"][k])


def test_a_tilt_of_another_area_stays_out(motion, monkeypatch):
    P, reg, j2 = motion
    _rounds(monkeypatch, "shows 6 % of the area of the +0° tilt (moved out of the field)", [40.0, 55.0])
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    assert [x["tilt_deg"] for x in s3["series"][0]["rejected"]] == [20.0]
    assert not _enabled_20(P, j3)                    # (was given back: the first round's largest jump was smaller)
    assert s3["series"][0]["jump_max_a"] == 40.0     # the better round's alignment is still the one kept


def test_a_tilt_left_out_for_a_jump_comes_back(motion, monkeypatch):
    P, reg, j2 = motion
    _rounds(monkeypatch, "out of line with its neighbours by 300 Å", [40.0, 55.0])
    j3 = tomojobs.new_job(P, "TomoAlign", dict(tilts=j2.id), dict(apix=APIX, fiducial_nm=10.0))
    s3 = reg["TomoAlign"].run(P, j3)
    assert not s3["series"][0].get("rejected")
    assert _enabled_20(P, j3)
