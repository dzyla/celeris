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


def test_compressed_eer_is_an_eer_movie(tmp_path):
    """x.eer.bz2 / .gz / .xz is EER for every test of the movie's kind: its fractions are not held to the job's
    first movie's count (1000 and 979 hardware frames give 25 and 24 fractions at grouping 40: the shorter one was
    refused as a truncated file), its dose is not judged per frame, and its frame count is not read from a header."""
    from types import SimpleNamespace
    import pandas as pd
    from celeris import movieio, pipeline_jobs, pipeline_movie
    assert set(movieio.COMPRESSED) == set(pp.MOVIE_COMPRESSION)
    for name, want in (("a.eer", True), ("A.EER", True), ("a.tif", False), ("a.mrc.gz", False), ("eer.tif.bz2", False),
                       *((f"a.eer{z}", True) for z in pp.MOVIE_COMPRESSION), *((f"a.tiff{z}", False) for z in pp.MOVIE_COMPRESSION)):
        assert pp.is_eer(f"/data/{name}") is want, name
    wrote = []
    project = SimpleNamespace(update_params=lambda job, **kw: wrote.append(kw),
                              movies=lambda j: pd.DataFrame(dict(path=j)))
    job = SimpleNamespace(params=dict(movie_frames=25))
    for path in ("m.eer", "m.eer.bz2", "m.eer.gz", "m.eer.xz"):
        pipeline_movie._same_length(project, job, path, 24, True)              # one fraction fewer: not truncated
        pipeline_movie._same_length(project, SimpleNamespace(params={}), path, 24, True)
        assert pipeline_jobs._eer(project, [path]) and moviejobs.first_frames([str(tmp_path / path)]) == 0
    assert wrote == []                                      # (no movie_frames recorded from an EER movie)
    for path in ("m.tif", "m.tif.bz2"):
        with pytest.raises(ValueError, match="24 frames, the job's movies have 25"):
            pipeline_movie._same_length(project, job, path, 24, True)
        pipeline_movie._same_length(project, SimpleNamespace(params={}), path, 49, True)
        assert not pipeline_jobs._eer(project, [path])
    assert wrote == [dict(movie_frames=49)] * 2


@pytest.mark.parametrize("ext", [".tif", ".mrc", ".eer"])
@pytest.mark.parametrize("suf,mod", [(".bz2", bz2), (".gz", gzip), (".xz", lzma)])
def test_compressed_movie_header_and_decoded_size(tmp_path, ext, suf, mod):
    """A compressed movie's frame size is read from its decompressed stream: the gain estimate's shape group
    (gainest._header_key, EER upsampling applied), Import's header, and Polish's decoded size for its decoder count
    (the frames plus the decompressed bytes held at once). Before: no header (key None) and size 0."""
    from celeris import gainest, jobview, polish
    p = _plain(tmp_path, ext)
    if ext == ".tif":                                    # (frames as pages, not one RGB page)
        tifffile.imwrite(str(p), FRAMES, photometric="minisblack")
    q = tmp_path / f"m{ext}{suf}"
    q.write_bytes(mod.compress(p.read_bytes()))
    prm = dict(eer_upsampling=2, eer_grouping=1)
    assert gainest._header_key(str(q), prm) == gainest._header_key(str(p), prm) is not None
    hp, hq = jobview._header(str(p)), jobview._header(str(q))
    assert (hq["ny"], hq["nx"]) == (hp["ny"], hp["nx"]) == (24, 40)
    if ext == ".mrc":
        assert hq["frames"] == hp["frames"] == 3 and hq["mode"] == hp["mode"]
    eer = dict(eer_upsampling=1, eer_grouping=1)
    assert polish._movie_bytes(str(p), eer) > 0
    assert polish._movie_bytes(str(q), eer) == polish._movie_bytes(str(p), eer) + p.stat().st_size
