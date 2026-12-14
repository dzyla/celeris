# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The particle loader's read speed in the run log: sources count the image bytes they read (as stored)."""
import mrcfile
import numpy as np
import pandas as pd

from celeris import engine
from celeris.sources import StackSource


def _stack(path, n, box, dtype):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.random.default_rng(0).normal(size=(n, box, box)).astype(dtype))
        m.voxel_size = 2.0


def test_bytes_read_counts_stored_bytes(tmp_path):
    p32, p16 = str(tmp_path / "a.mrcs"), str(tmp_path / "b.mrcs")
    _stack(p32, 10, 32, np.float32)
    _stack(p16, 6, 32, np.float16)
    for p, n, item in ((p32, 10, 4), (p16, 6, 2)):
        src = StackSource(p, apix=2.0)
        assert src.bytes_read == 0
        rows = sum(len(r) for r, _ in src.chunks(threads=2, native16=True))
        assert rows == n and src.bytes_read == n * 32 * 32 * item
        sub = StackSource(p, apix=2.0)
        sub.subset(np.arange(0, n, 2))
        list(sub.chunks(threads=2))
        assert sub.bytes_read == len(range(0, n, 2)) * 32 * 32 * item


def test_load_rate_text():
    class S:
        bytes_read = 0
    s = S()
    r = engine._LoadRate(s)
    assert r.text() == ""                      # nothing read yet
    s.bytes_read = 3_200_000_000
    t = r.text(total=True)
    assert t.startswith(", 3.2 GB at ") and t.endswith(" MB/s")
    assert engine._LoadRate(object()).text() == ""      # a source that does not count
