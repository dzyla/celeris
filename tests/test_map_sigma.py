# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A contour level in sd (the model page's sigma readout and buttons, the Studio's sd levels, a view spec's
{"sigma": k}) is in ONE unit: the standard deviation of the map file as written - every voxel, the float values.
The server computes it once (gallery.map_sd) and sends it in each payload's header; the pages convert through it.
Before, each page took the rmsd of the shown cube's 8-bit values: 1.1 - 1.2 x the file's value for an unmasked map,
3 - 4 x for a masked map shown in a tight cube, and another number with dust hidden or another load size."""
import json
import os
import struct

import numpy as np
import pytest

from celeris import gallery, modelmaps, studio
from celeris.maputil import write_mrc

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")


def _head(payload: bytes) -> dict:
    n = struct.unpack("<I", payload[:4])[0]
    return json.loads(payload[4:4 + n])


def _masked_map(n=96, r=14.0, seed=0, scale=1.0):
    """A particle in the middle of a box that is mostly empty (a masked map): the shown cube is a small part of it."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices((n, n, n), dtype=np.float32) - n // 2
    d = np.sqrt(x * x + y * y + z * z)
    v = (np.clip(r - d, 0, 4) / 4 * (1 + 0.3 * np.sin(x / 3.0) * np.cos(y / 2.5))).astype(np.float32)
    v += (d < r + 4) * 0.03 * rng.standard_normal(v.shape).astype(np.float32)
    return (scale * v).astype(np.float32)


def test_map_sd_is_the_whole_maps_standard_deviation():
    rng = np.random.default_rng(1)
    v = (rng.standard_normal((21, 34, 55)) * 3 + 7).astype(np.float32)
    mean, sd = gallery.map_sd(v)
    assert mean == pytest.approx(float(v.astype(np.float64).mean()), rel=1e-12)
    assert sd == pytest.approx(float(v.astype(np.float64).std()), rel=1e-10)
    assert gallery.map_sd(v[::2, ::-1])[1] == pytest.approx(float(v[::2, ::-1].astype(np.float64).std()), rel=1e-10)
    assert gallery.map_sd(np.zeros((0, 4, 4), np.float32)) == (0.0, 0.0)


def test_every_payload_of_a_map_carries_the_files_sd(tmp_path):
    v = _masked_map()
    path = write_mrc(str(tmp_path / "m.mrc"), v, 1.1)
    want = float(v.astype(np.float64).std())
    heads = [_head(gallery.volume_payload(path, **kw)) for kw in (
        dict(), dict(dust=False), dict(size=48), dict(crop=False), dict(frame_a=40.0), dict(smooth=True),
        dict(filt=(-60.0, 0.0)), dict(dust_level=0.5))]
    assert heads[0]["crop"] < heads[3]["crop"] == 96           # (the tight cube is a part of the box)
    for h in heads:
        assert h["sd"] == pytest.approx(want, rel=1e-9), h.get("sd")
        assert h["mean"] == pytest.approx(float(v.astype(np.float64).mean()), rel=1e-9)
    # the shown cube's 8-bit rmsd, the unit of before, is another number - and one per payload
    def old(h, payload):
        d = np.frombuffer(payload, np.uint8, int(np.prod(h["shape"])), len(payload) - int(np.prod(h["shape"])))
        return float(d.astype(np.float64).std()) / 255 * (h["max"] - h["min"])
    p0 = gallery.volume_payload(path)
    assert old(_head(p0), p0) > 1.5 * want


def test_a_comparisons_maps_carry_their_files_sd_in_the_common_units(tmp_path):
    a, b = _masked_map(seed=0), _masked_map(seed=0, scale=2.5)
    pa, pb = write_mrc(str(tmp_path / "a.mrc"), a, 1.1), write_mrc(str(tmp_path / "b.mrc"), b, 1.1)
    h = _head(gallery.compare_payload([pa, pb], size=64))
    sa = float(a.astype(np.float64).std())
    assert h["sd"][0] == pytest.approx(sa, rel=1e-9)
    assert h["sd"][1] == pytest.approx(abs(h["scale"][1]) * 2.5 * sa, rel=1e-4)      # (b scaled to a: ~ a's own)
    assert h["sd"][1] == pytest.approx(sa, rel=0.02)


def test_an_overlaid_map_and_a_model_pages_map_carry_the_files_sd(tmp_path):
    v = _masked_map()
    w = _masked_map(seed=3, scale=0.7)
    pv, pw = write_mrc(str(tmp_path / "v.mrc"), v, 1.1), write_mrc(str(tmp_path / "w.mrc"), w, 1.1)
    h = _head(studio.overlay_payload(pw, pv, (36, 36, 36), (24, 24, 24), (24, 24, 24)))
    assert h["sd"] == pytest.approx(float(w.astype(np.float64).std()), rel=1e-9) and "rms" not in h
    st = modelmaps._stats(w)
    assert st["rms"] == pytest.approx(float(w.astype(np.float64).std()), rel=1e-9)
    assert st["mean"] == pytest.approx(float(w.astype(np.float64).mean()), rel=1e-9)


def test_the_pages_convert_through_the_headers_sd():
    """No page computes a sigma of its own from the shown bytes."""
    read = lambda n: open(os.path.join(WEB, n), encoding="utf-8").read()
    mr = read("modelreport.js")
    assert "const sigmaOf = () => { const hd = vw.head; return hd && hd.sd > 0 ? hd.sd : null; };" in mr
    assert "_rmsHead" not in mr and "over the shown cube" not in mr
    vj = read("view.js")
    assert "sdOf(m.head, i)" in vj and "sdOf(hd, 0)" in vj and "rmsOf" not in vj
    sl = read("ssviewload.js")
    assert "rmsOf" not in sl and "const sd = hd && (Array.isArray(hd.sd) ? hd.sd[0] : hd.sd);" in sl
    assert "levelValue(L, h.sd, h.mean)" in read("ssviewlook.js")
    sm = read("studiomaps.js")
    live = sm[sm.index("async function pump(S) {"):sm.index("function liveEnd()")]
    assert "S.viewer.setLevel(L.level);" in live and "rmsOf" not in live


def test_the_studio_guide_says_what_sigma_is():
    """docs/studio.md's map threshold: σ is the map file's standard deviation (it said the rmsd of the shown map, the
    unit before gallery.map_sd)."""
    doc = open(os.path.join(os.path.dirname(__file__), "..", "docs", "studio.md"), encoding="utf-8").read()
    assert "rmsd of the shown map" not in doc
    assert "standard deviation of the map file's values" in doc
