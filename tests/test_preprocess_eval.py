# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/preprocess_eval.py's choice of movies (no GPU): the movies of the folder that cryoSPARC's results name, not
every *.mrc* in it - a map kept beside the movies was read as a 128-frame movie and stopped the run. Whole stems
(001.mrc is not m_001, m_01 not m_010; grid1.0001 and grid1.0002 are two movies).

    CELERIS_DEVICE=cpu pytest -q tests/test_preprocess_eval.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import preprocess_eval as pe  # noqa: E402


def test_only_the_movies_cryosparc_names_are_read(tmp_path):
    mov = tmp_path / "movies"
    mov.mkdir()
    for f in ("m_001.tif", "m_002.mrc", "m_003.eer", "m_010.tiff", "m_004.mrc.bz2", "abinitio_volume.mrc",
              "gain.mrc", "m_001_dw.mrc", "notes.txt", "m_005.tif", "grid1.0001.tif", "grid1.0002.tif", "001.mrc"):
        (mov / f).write_bytes(b"x")
    cs_mics = tmp_path / "cs"
    cs_mics.mkdir()
    (cs_mics / "0002_m_002_patch_aligned_doseweighted.mrc").write_bytes(b"x")
    parts = ["J9/motioncorrected/0001_m_001_patch_aligned_doseweighted.mrc", "0003_m_003_patch_aligned.mrc",
             "0004_m_004_patch_aligned_doseweighted.mrc", "m_010.mrc", "0005_grid1.0001_patch_aligned_doseweighted.mrc"]
    got = [os.path.basename(p) for p in pe.movie_files(str(mov), parts, str(cs_mics), str(mov / "gain.mrc"))]
    assert got == ["grid1.0001.tif", "m_001.tif", "m_002.mrc", "m_003.eer", "m_004.mrc.bz2", "m_010.tiff"]
    assert pe.cs_movie(">J9/0005_grid1.0001_patch_aligned_doseweighted.mrc") == "grid1.0001"   # (stems with dots:
    assert pe.cs_movie("12_m_7_rigid_aligned.mrc") == "m_7"                                   # not cut at the first)
    assert pe.movie_files(str(mov), [], "", "") == []                # nothing to compare with: no movie
    assert [os.path.basename(p) for p in pe.movie_files(str(mov), ["m_01.mrc"], "", "")] == []   # m_010 is not m_01
