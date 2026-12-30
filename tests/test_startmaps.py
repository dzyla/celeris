# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starting maps that look like one structure (startmaps): a copy of a map is flagged, a map of another arrangement is
not; InitialModel's classes are compared the same way, and the check only warns. The alignment's global search is slow
on a CPU (minutes per pair under load), so the CPU tests compare maps already in one frame and the turned-copy test
that aligns runs only where a GPU is.

    CELERIS_DEVICE=cpu pytest -q tests/test_startmaps.py
"""
import numpy as np
import pytest
from scipy import ndimage

from celeris import startmaps

B, APIX = 32, 2.0                      # (the 20 - 8 A band mid-way to Nyquist, 4 A)


def _blobs(centres, sigma):
    r = np.arange(B, dtype=np.float32) - B // 2
    z, y, x = np.meshgrid(r, r, r, indexing="ij")
    v = np.zeros((B, B, B), np.float32)
    for c, s in zip(centres, sigma):
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s ** 2))
    return v


_A = _blobs([(0, 0, 0), (4, 1, -2), (-4, 3, 1), (1, -5, 3), (-2, -1, -5), (6, -3, 3), (-6, 0, -3)],
            [1.6, 1.2, 1.4, 1.1, 1.5, 1.2, 1.3])
_C = _blobs([(0, 0, 0), (-7, -2, 4), (3, 7, 0), (-1, 4, -7), (5, -5, -5), (0, -8, 1), (8, 2, 2), (2, 2, 8)],
            [2.4, 0.9, 1.0, 1.8, 0.8, 2.0, 1.1, 0.9])


def _copy(v, seed=0):
    """Another reconstruction of one structure: the map with 5 % noise."""
    return v + 0.05 * float(v.std()) * np.random.default_rng(seed).standard_normal(v.shape).astype(np.float32)


def _in_frame(a, b, apix):            # (the measure without the search: maps already in one frame)
    return startmaps.band_fsc(a, b, startmaps._soft_mask(a, b), apix)


def test_a_copy_is_the_same_structure_and_another_arrangement_is_not(monkeypatch):
    dup, other = _copy(_A), _C
    r_dup, r_other = _in_frame(dup, _A, APIX), _in_frame(other, _A, APIX)
    assert r_dup >= startmaps.SIMILAR_FSC > r_other, (r_dup, r_other)
    assert startmaps.band_fsc(_A, _A, np.ones_like(_A), 12.0) is None           # (12 A pixels: Nyquist 24 A, no shell)
    monkeypatch.setattr(startmaps, "map_similarity", _in_frame)
    lines = []
    pairs = startmaps.similar_pairs({1: _A, 2: dup, 3: other}, APIX, log=lines.append, on_cpu=True)
    assert [(i, j) for i, j, _ in pairs] == [(1, 2)], pairs
    assert len(lines) == 3                                   # (each pair compared and logged)
    w = startmaps.similar_warning(1, 2)
    assert w.startswith("Maps 1 and 2 look like the same structure") and "one more class" in w

    def one_broken(a, b, apix):                              # (one pair that cannot be compared leaves the others)
        if a is other or b is other:
            raise RuntimeError("no memory")
        return _in_frame(a, b, apix)
    monkeypatch.setattr(startmaps, "map_similarity", one_broken)
    lines = []
    assert [(i, j) for i, j, _ in startmaps.similar_pairs({1: _A, 2: dup, 3: other}, APIX, log=lines.append,
                                                          on_cpu=True)] == [(1, 2)]
    assert sum("not compared" in x for x in lines) == 2


def test_initial_model_classes_warn_and_a_failed_comparison_never_raises(tmp_path, monkeypatch):
    from celeris.jobs_initial import similar_class_maps
    from celeris.maputil import write_mrc
    for r, v in ((1, _A), (2, _copy(_A, 1)), (3, _C)):
        write_mrc(str(tmp_path / f"class{r:02d}_map_nomask.mrc"), v, APIX)

    class _Job:
        def find(self, name):
            p = tmp_path / name
            return str(p) if p.exists() else None
    real = startmaps.similar_pairs
    monkeypatch.setattr(startmaps, "map_similarity", _in_frame)
    monkeypatch.setattr(startmaps, "similar_pairs", lambda *a, **k: real(*a, **k, on_cpu=True))
    w = similar_class_maps(_Job(), [1, 2, 3], log=lambda *a: None)
    assert len(w) == 1 and w[0].startswith("Classes 1 and 2 look like the same structure"), w
    assert similar_class_maps(_Job(), [1], log=lambda *a: None) == []          # (one class: nothing to compare)

    def broken(*a, **k):
        raise RuntimeError("no device")
    monkeypatch.setattr(startmaps, "similar_pairs", broken)
    lines = []
    assert similar_class_maps(_Job(), [1, 2, 3], log=lines.append) == []       # (a warning check: never fails a job)
    assert any("not compared" in x for x in lines)
    monkeypatch.setattr(startmaps, "similar_pairs", real)
    monkeypatch.setattr("celeris.gpu.available", lambda: False)
    lines = []
    assert similar_class_maps(_Job(), [1, 2, 3], log=lines.append) == []       # (no GPU: not compared, and said)
    assert any("runs on a GPU" in x for x in lines)


def test_a_turned_and_shifted_copy_is_found_by_the_alignment():
    from celeris import gpu
    if not gpu.available():
        pytest.skip("the alignment's global search runs on a GPU")
    dup = ndimage.shift(ndimage.rotate(_copy(_A), 40, axes=(1, 2), reshape=False, order=3), (1.0, -2.0, 1.5),
                        order=3)
    r_dup, r_other = startmaps.map_similarity(dup, _A, APIX), startmaps.map_similarity(_C, _A, APIX)
    assert r_dup >= startmaps.SIMILAR_FSC > r_other, (r_dup, r_other)
    assert [(i, j) for i, j, _ in startmaps.similar_pairs({1: _A, 2: dup, 3: _C}, APIX, log=lambda *a: None)] \
        == [(1, 2)]
