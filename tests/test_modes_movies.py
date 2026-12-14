# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D's movies (modes.mode_movies / write_mp4 / job_movies): each mode as a GIF and, when an ffmpeg is here
(studio_movie.encoder), the same pictures as an H.264 MP4 with finer steps; without ffmpeg no MP4 and no error. A
finished job made before MP4s gets them from its own files (job_movies, python -m celeris.modes movies). CPU only."""
import json
import os
import subprocess
import types

import numpy as np
import pytest

from celeris import modes as md
from celeris import studio_movie


def _volumes(b=24):
    z, y, x = np.mgrid[:b, :b, :b] - b / 2
    mean = np.exp(-((x - 3) ** 2 + y ** 2 + z ** 2) / 12.0).astype(np.float32)
    mode = (np.exp(-((x + 4) ** 2 + y ** 2 + z ** 2) / 10.0) * x / b).astype(np.float32)
    return mean, (mode / np.linalg.norm(mode))[None]


def _frames(path):
    exe = studio_movie.encoder()["exe"]
    probe = os.path.join(os.path.dirname(exe), "ffprobe")
    if not os.path.isfile(probe):
        return None
    r = subprocess.run([probe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,nb_read_frames", "-of", "json", path], capture_output=True, text=True)
    return json.loads(r.stdout)["streams"][0]


def test_gif_and_mp4(tmp_path):
    if not studio_movie.encoder()["encoder"]:
        pytest.skip("no ffmpeg here")
    mean, basis = _volumes()
    out = lambda n: str(tmp_path / n)  # noqa: E731
    gifs, movies = md.mode_movies(out, mean, basis, np.array([0.3]), [0.05], [0.2], [1], 2.0, None)
    assert gifs == [out("mode1_noise.gif")] and movies == [out("mode1_noise.mp4")]     # (|cc| 0.2: noise, named so)
    assert os.path.getsize(movies[0]) > 1000
    st = _frames(movies[0])
    if st:
        assert st["codec_name"] in ("h264", "mpeg4")
        assert int(st["nb_read_frames"]) == (2 * md.MP4_STEPS - 2) * md.MP4_CYCLES


def test_no_ffmpeg_writes_gif_only(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_movie, "encoder", lambda refresh=False: {"encoder": None, "exe": None})
    mean, basis = _volumes()
    said = []
    gifs, movies = md.mode_movies(lambda n: str(tmp_path / n), mean, basis, np.array([0.3]), [0.05], [0.9], [1], 2.0,
                                  None, log=said.append)
    assert movies == [] and gifs == [str(tmp_path / "mode1.gif")] and os.path.isfile(gifs[0])
    assert any("no ffmpeg" in s for s in said)


def test_job_movies_from_a_finished_job(tmp_path, monkeypatch):
    """job_movies reads the job's mean / mode / mask maps and summary and writes mode<k>[_noise].mp4 beside them."""
    if not studio_movie.encoder()["encoder"]:
        pytest.skip("no ffmpeg here")
    from celeris.maputil import write_mrc
    mean, basis = _volumes()
    files = {"mean.mrc": mean, "mode_01.mrc": basis[0], "mode_02.mrc": -basis[0]}
    for n, v in files.items():
        write_mrc(str(tmp_path / n), v, 2.0)
    job = types.SimpleNamespace(name="007_modes3d_t", params={"filter_res_a": 8.0, "series_range": 2.0},
                                find=lambda n: str(tmp_path / n) if (tmp_path / n).exists() else None,
                                out=lambda n: str(tmp_path / n))
    summary = {"modes": [dict(mode=1, sd=0.3, sd_rel_mean=0.05, half_cc=0.8, display_res_a=8.0),
                         dict(mode=2, sd=0.2, sd_rel_mean=0.03, half_cc=0.1, display_res_a=12.0)]}
    written = {}
    prj = types.SimpleNamespace(job=lambda j: job, summary_of=lambda j: dict(summary), rel=os.path.basename,
                                write_summary=lambda j, s: written.update(s))
    movies = md.job_movies(prj, 7, log=lambda *a: None)
    assert [os.path.basename(m) for m in movies] == ["mode1.mp4", "mode2_noise.mp4"]
    assert written["movies"] == ["mode1.mp4", "mode2_noise.mp4"] and written["modes"] == summary["modes"]
