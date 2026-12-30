# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/structor_precision_coverage.py: the extended local-resolution bands (5-6 and > 6 A) split the record's > 5 band
and leave the older bands as they were; analyse reads the band count from the counts file. CPU, synthetic counts."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("spc_under_test", os.path.join(ROOT, "scripts",
                                                                                       "structor_precision_coverage.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(os.path.join(ROOT, "scripts"))


def _counts(nb, rng, n_maps=4, n_cuts=3):
    """counts as `score` writes them; the 5-band file's last band is the sum of the 6-band file's last two."""
    six = rng.integers(5, 40, size=(n_maps, n_cuts, 6, 2))
    six[..., 0] = np.minimum(six[..., 0], six[..., 1])
    def fields(m, c, k):
        a = six[m, c]
        if nb == 5:
            a = np.vstack([a[:4], a[4:].sum(0, keepdims=True)])
        return dict(rec=[a[:, 0].tolist(), a[:, 1].tolist()], prec=[a[:, 0].tolist(), a[:, 1].tolist()],
                    scov=[a[:, 0].tolist(), a[:, 1].tolist()], pin=[3, 4], n_pred=5)
    per = [dict(emdb=f"EMD-{m}", notes={f: {} for f in ("structor", "ma_b", "ma_entropy", "ma_raw")},
                fields={f: [fields(m, c, f) for c in range(n_cuts)] for f in ("structor", "ma_b", "ma_entropy", "ma_raw")})
           for m in range(n_maps)]
    return dict(maps=[p["emdb"] for p in per], res=[5.0] * n_maps, per_map=per, arguments={},
                cuts={f: [None, 0.1, 0.2] for f in ("structor", "ma_b", "ma_entropy", "ma_raw")}), six


def test_extended_bands_split_the_last_band_and_keep_the_others(tmp_path):
    spc = _load()
    rng = np.random.default_rng(0)
    try:
        spc.use_bands(5)
        assert spc.BANDS[-1] == ">5" and spc._all() == 6 and spc.LOW == [2, 3, 4]
        spc.use_bands(6)
        assert spc.BANDS[-2:] == ["5-6", ">6"] and spc._all() == 7 and spc.LOW == [2, 3, 4, 5]
        assert spc.EDGES[6][:4] == spc.EDGES[5][:4] and spc.EDGES[6][4:] == ((5.0, 6.0), (6.0, 99))
        for nb in (5, 6):
            spc.use_bands(nb)
            C, six = _counts(nb, np.random.default_rng(1))
            f = tmp_path / f"counts{nb}.json"
            f.write_text(json.dumps(C))
            arr = spc._arr(C, "structor", "rec")
            assert arr.shape == (4, 3, nb + 2, 2)
            assert np.allclose(arr[:, :, nb + 1], arr[:, :, :nb].sum(2))            # "all" = the bands' sum
            assert np.allclose(arr[:, :, nb], arr[:, :, 2:nb].sum(2))               # "low" = from 3.5 A
        spc.use_bands(5)
        a5 = spc._arr(_counts(5, np.random.default_rng(1))[0], "structor", "rec")
        spc.use_bands(6)
        a6 = spc._arr(_counts(6, np.random.default_rng(1))[0], "structor", "rec")
        assert np.allclose(a5[:, :, :4], a6[:, :, :4])                              # older bands unchanged
        assert np.allclose(a5[:, :, 4], a6[:, :, 4:6].sum(2))                       # > 5 = 5-6 + > 6
    finally:
        spc.use_bands(5)


def test_a_worker_sets_the_bands_of_its_job_before_loading_the_harness(monkeypatch):
    """score's workers take the band set from their job: a worker process that does not inherit the parent's module
    state (spawn / forkserver) would otherwise score `--bands extended` with the record's five bands."""
    import argparse
    spc = _load()
    seen = []

    def harness(root):
        seen.append(len(spc.BANDS))
        raise RuntimeError("stop")
    monkeypatch.setattr(spc, "_harness", harness)
    try:
        for bands, n in (("extended", 6), ("record", 5)):
            spc.use_bands(5 if n == 6 else 6)                       # the module state of a fresh or another process
            with pytest.raises(RuntimeError, match="stop"):
                spc._score_map((argparse.Namespace(harness="", bands=bands), "EMD-0", None))
        assert seen == [6, 5]
    finally:
        spc.use_bands(5)
