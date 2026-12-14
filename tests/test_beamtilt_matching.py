# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Beam-tilt groups matched to movies (beamtilt.py): movies added to an Import job later. Fast CPU checks beside test_beamtilt_groups.py (slow, excluded from CI), whose movie and
star helpers they use.

    pytest -q tests/test_beamtilt_matching.py
"""
import os
import sys

import numpy as np

from celeris import beamtilt as bt
from celeris.project import Project

sys.path.insert(0, os.path.dirname(__file__))
from test_beamtilt_groups import TEMPLATE, _epu_movies, _micrographs_star  # noqa: E402


def test_a_late_movie_of_an_unseen_group_is_not_put_in_another(tmp_path):
    """Movies added to an Import job later (Continue, a Live session) are placed by the job's rule: an EPU class the
    job did not see first is a group of its own (it went to the job's first class), and a movie a RELION star does not
    name is "unmatched" also when every first movie was named (it went to the star's first group)."""
    from celeris.moviejobs import ImportSettings, import_job
    paths, truth = _epu_movies(str(tmp_path / "Data"))
    keep = [p for p, c in zip(paths, truth) if c in ("1149084", "1149087")]
    later = [p for p, c in zip(paths, truth) if c == "1149090"][0]
    for p in paths:
        if p not in keep:
            os.rename(p, p + ".later")
    prj = Project(str(tmp_path / "prj"))
    j = import_job(prj, ImportSettings(movies=str(tmp_path / "Data"), beam_tilt_groups="epu_name"))
    assert sorted(bt.load(prj, j)["names"]) == ["1149084", "1149087"]
    os.rename(later + ".later", later)
    prj.import_movies([later], job=prj.job(j), live=True)
    m = prj.movies(j)
    r = bt.movie_groups(prj, m["id"])
    i = int(np.flatnonzero(m["path"].to_numpy() == os.path.abspath(later))[0])
    assert r["names"][r["group"][i]] == "1149090"
    # relion: a movie the star does not name, joined after an import whose every movie it named
    grp = np.array([list(TEMPLATE).index(c) % 2 for c in truth])
    named = [p for p in paths if p in keep]
    star = _micrographs_star(str(tmp_path / "micrographs.star"), named, grp[:len(named)], [(0.3, -0.2), (-0.25, 0.4)])
    prj2 = Project(str(tmp_path / "prj2"))
    d2 = tmp_path / "Data2"
    d2.mkdir()
    for p in named:
        os.link(p, d2 / os.path.basename(p))
    j2 = import_job(prj2, ImportSettings(movies=str(d2), beam_tilt_groups="relion", optics_star=star))
    assert "unmatched" not in bt.load(prj2, j2)["names"]
    os.link(later, d2 / os.path.basename(later))
    prj2.import_movies([str(d2 / os.path.basename(later))], job=prj2.job(j2), live=True)
    m2 = prj2.movies(j2)
    r2 = bt.movie_groups(prj2, m2["id"])
    i2 = int(np.flatnonzero(m2["path"].to_numpy() == os.path.abspath(str(d2 / os.path.basename(later))))[0])
    assert r2["names"][r2["group"][i2]] == "unmatched" and r2["optics"][r2["group"][i2]] == {}
