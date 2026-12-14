# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Import: gain / defect references beside the movies are left out wherever the word is in the name."""
import os

from celeris.moviejobs import is_reference, movie_paths


def test_reference_names():
    for name in ["gain.mrc", "K2-gain170629.mrc", "Gain_ref.tiff", "movies_gain.tif", "CountRef_grid1.mrc",
                 "SuperRef_x.mrc", "defects.txt", "x_norm.mrc", "norm-ref.mrc"]:
        assert is_reference("/data/" + name), name
    for name in ["20170629_00021_frameImage.tif", "FoilHole_1_Data_2_fractions.tiff", "mic_again.tif",
                 "normal_01.tif", "abnormal.mrc", "Movie_0001.eer"]:
        assert not is_reference("/data/" + name), name


def test_movie_paths_skip_gain(tmp_path):
    for name in ["20170629_00021_frameImage.tif", "20170629_00022_frameImage.tif", "K2-gain170629.mrc"]:
        (tmp_path / name).write_bytes(b"x")
    got = [os.path.basename(p) for p in movie_paths(str(tmp_path))]
    assert got == ["20170629_00021_frameImage.tif", "20170629_00022_frameImage.tif"]


def _movies(tmp_path, n=3):
    d = tmp_path / "movies"
    d.mkdir()
    for i in range(n):
        (d / f"m{i}.tif").write_bytes(b"x" * 4096)
    return str(d)


def test_reimport_after_delete(tmp_path):
    """Deleting an Import job and importing the folder again gave a job with 0 movies (the deleted job kept them)."""
    from celeris.moviejobs import ImportSettings, import_job
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    d = _movies(tmp_path)
    a = import_job(p, ImportSettings(movies=d))
    ids = sorted(p.movies(a)["id"])
    p.delete_job(a)
    b = import_job(p, ImportSettings(movies=d))
    assert sorted(p.movies(b)["id"]) == ids                      # the same rows, now the new job's
    assert p.summary_of(b)["movies"] == 3


def test_import_twice_says_so(tmp_path):
    import pytest
    from celeris.moviejobs import ImportSettings, import_job
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    d = _movies(tmp_path)
    a = import_job(p, ImportSettings(movies=d))
    with pytest.raises(ValueError, match="in the project already"):
        import_job(p, ImportSettings(movies=d))
    (tmp_path / "movies" / "m9.tif").write_bytes(b"x" * 4096)  # one more: a job with the new movie, and a warning
    b = import_job(p, ImportSettings(movies=d))
    assert len(p.movies(b)) == 1
    assert "imported before" in p.summary_of(b)["warnings"][0] and a.name in p.summary_of(b)["warnings"][0]


def test_gain_beside_the_movies_is_suggested(tmp_path):
    """Import skips the gain file; the MotionCtf suggestion after it fills the gain reference in."""
    from celeris.jobinputs import suggest_next
    from celeris.moviejobs import ImportSettings, import_job
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    d = _movies(tmp_path)
    (tmp_path / "movies" / "K2-gain170629.mrc").write_bytes(b"x")
    (tmp_path / "movies" / "defects.txt").write_bytes(b"x")
    a = import_job(p, ImportSettings(movies=d))
    assert len(p.movies(a)) == 3
    s = next(x for x in suggest_next(p, a.id) if x["type"] == "MotionCtf")
    assert s["settings"] == {"gain": str(tmp_path / "movies" / "K2-gain170629.mrc")}
    assert "K2-gain170629.mrc" in s["why"]
