# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compressed movies as EMPIAR deposits them (pbzip2: x.tif.bz2; DownloadEMPIAR fetches them and Import's pattern
names them): read as the plain file is. Before, a TIFF or EER under bz2 / gzip went to mrcfile, which read the TIFF
bytes as an MRC header and returned a 0-d array with warnings only. CPU, < 1 s.

    pytest -q tests/test_compressed_movies.py
"""
import os
import bz2
import gzip
import lzma

import mrcfile
import numpy as np
import pytest
import tifffile

from celeris import moviejobs, preprocess as pp
from test_wpc_eer import write_eer

FRAMES = (np.arange(3 * 24 * 40) % 11).astype(np.uint8).reshape(3, 24, 40)      # rectangular, as K3 frames are


def _plain(tmp_path, ext):
    p = tmp_path / f"m{ext}"
    if ext == ".tif":
        tifffile.imwrite(str(p), FRAMES)
    elif ext == ".mrc":
        with mrcfile.new(str(p)) as m:
            m.set_data(FRAMES.astype(np.int8))
    else:
        write_eer(str(p), [(np.array([3, 70, 500]), np.array([1, 2, 3])), (np.array([9]), np.array([4]))], (24, 40))
    return p


@pytest.mark.parametrize("ext", [".tif", ".mrc", ".eer"])
@pytest.mark.parametrize("suf,mod", [(".bz2", bz2), (".gz", gzip), (".xz", lzma)])
def test_compressed_movie_reads_as_the_plain_one(tmp_path, ext, suf, mod):
    p = _plain(tmp_path, ext)
    q = tmp_path / f"m{ext}{suf}"
    q.write_bytes(mod.compress(p.read_bytes()))
    a = pp.read_movie(str(p), eer_grouping=1)
    b = pp.read_movie(str(q), eer_grouping=1)
    assert b.shape == a.shape and a.ndim == 3 and np.array_equal(a, b)


def test_folder_of_compressed_movies_is_imported_and_zstd_refused(tmp_path):
    p = _plain(tmp_path, ".tif")
    (tmp_path / "m.tif.bz2").write_bytes(bz2.compress(p.read_bytes()))
    p.unlink()
    assert [os.path.basename(x) for x in moviejobs.movie_paths(str(tmp_path))] == ["m.tif.bz2"]
    (tmp_path / "n.tif.zst").write_bytes(b"\x28\xb5\x2f\xfd")
    with pytest.raises(ValueError, match="zst-compressed"):
        pp.read_movie(str(tmp_path / "n.tif.zst"))
