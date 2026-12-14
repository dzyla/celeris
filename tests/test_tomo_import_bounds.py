# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoImport from mdoc files on detectors and microscopes outside the first data sets: frames turned against the
mdoc's image (a K3's 4092-wide frames of ImageSize 5760 4092), EER movies (their width was not read, so a binned
mdoc's PixelSpacing was taken as the movies'), and a 200 kV mdoc imported at the default 300 kV. CPU, < 2 s.

    pytest -q tests/test_tomo_import_bounds.py
"""
import numpy as np
import pytest
import tifffile

from celeris import tomo_io
from test_wpc_eer import write_eer


def _tiff(path, ny, nx):
    tifffile.imwrite(str(path), np.zeros((1, ny, nx), np.uint8))
    return str(path)


def _md(px, size, binning=1):
    return dict(header={"PixelSpacing": str(px), "ImageSize": size, "Binning": str(binning)}, sections=[{}])


@pytest.mark.parametrize("ny,nx,size,binning,mdoc_px,true", [
    (4092, 5760, "5760 4092", 1, 0.83, 0.83),          # K3 as the image: unchanged
    (5760, 4092, "5760 4092", 1, 0.83, 0.83),          # frames turned: before 0.83 x 5760 / 4092 = 1.168
    (11520, 8184, "5760 4092", 1, 0.83, 0.415),        # super-resolution, frames turned: before 0.584
    (5760, 4092, "1440 1023", 4, 3.32, 0.83),          # a binned preview, frames turned
    (3838, 3710, "924 958", 4, 5.4, 1.35),             # K2, binned preview (the RELION 5 tutorial's kind)
])
def test_movie_pixel_size_with_turned_frames(tmp_path, ny, nx, size, binning, mdoc_px, true):
    m = _tiff(tmp_path / "m.tif", ny, nx)
    apix, how = tomo_io.mdoc_movie_apix(_md(mdoc_px, size, binning), [m])
    assert abs(apix - true) < 0.02 * true, (apix, how)


def test_eer_width_is_read(tmp_path):
    # before: movie_width 0 for EER, so PixelSpacing 1.6 of an mdoc saved at Binning 2 was the 0.8 A movies' pixel
    p = str(tmp_path / "m.eer")
    write_eer(p, [(np.array([5, 9000]), np.array([3, 7]))], (8, 4096))
    assert tomo_io.movie_width(p) == 4096
    apix, how = tomo_io.mdoc_movie_apix(_md(1.6, "2048 2048", 2), [p])
    assert abs(apix - 0.8) < 1e-6, how


def _mdoc(tmp_path, volt):
    lines = ["PixelSpacing = 2.0", f"Voltage = {volt}", "",
             "[T =   TiltAxisAngle = 85.0  Binning = 1  SpotSize = 5]", ""]
    for z, ang in enumerate((0.0, 3.0, -3.0)):
        lines += [f"[ZValue = {z}]", f"TiltAngle = {ang}", "ExposureDose = 3.0", f"SubFramePath = TS_1_{z}.tif",
                  "NumSubFrames = 8", f"DateTime = 16-Jul-24  18:4{z}:15", ""]
    p = tmp_path / "TS_1.mdoc"
    p.write_text("\n".join(lines), encoding="utf-8")
    return str(p)


def test_mdoc_voltage_against_the_setting(tmp_path):
    p = _mdoc(tmp_path, 200)
    with pytest.raises(ValueError, match="Voltage = 200 kV"):
        tomo_io.series_from_mdoc(p, apix=2.0)                    # (default kv 300: every CTF and dose weight wrong)
    ser, _ = tomo_io.series_from_mdoc(p, apix=2.0, kv=200.0)
    assert ser["kv"] == 200.0
    ser, _ = tomo_io.series_from_mdoc(_mdoc(tmp_path, 300), apix=2.0)
    assert ser["kv"] == 300.0


def test_series_without_pixel_size_or_tilt_angles_are_refused(tmp_path):
    from celeris.tomo_io import TomoImportSettings, read_tilt_series
    p = _mdoc(tmp_path, 300)
    txt = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8").write(txt.replace("PixelSpacing = 2.0\n", ""))
    with pytest.raises(ValueError, match="no pixel size"):         # before: apix 0 (a 0 A motion grid later)
        read_tilt_series(TomoImportSettings(mdoc=p))
    assert read_tilt_series(TomoImportSettings(mdoc=p, apix=2.0)).series[0]["apix"] == 2.0
    open(p, "w", encoding="utf-8").write(txt.replace("TiltAngle = 3.0\n", ""))
    with pytest.raises(ValueError, match="tilt angle of every tilt"):   # before: a NaN tilt row
        read_tilt_series(TomoImportSettings(mdoc=p))
