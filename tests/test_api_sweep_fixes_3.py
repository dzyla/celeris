# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""API regression tests (no GPU)."""
import base64
import io
import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_scene_movie_makes_its_output_folder(tmp_path):
    """Scene.movie into a folder that does not exist yet: ffmpeg opens no new folders, so the movie failed after
    every frame was drawn (render's PNG made its folder)."""
    from PIL import Image

    from celeris import placerender as pr
    buf = io.BytesIO()
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    class Page:
        def evaluate(self, js, args):
            return [url] * args[2]["count"] if "frames" in js else None

    s = object.__new__(pr.Scene)
    s.job, s.unit, s._camera, s.info, s.log = type("J", (), {"name": "j"})(), "u", None, {}, lambda *a: None
    s._session = lambda w, h, fn: fn(Page())
    out = s.movie(str(tmp_path / "renders" / "deep" / "m.gif"), seconds=0.2, fps=10, width=64, height=48)
    assert os.path.isfile(out) and os.path.dirname(out) == str(tmp_path / "renders" / "deep")
    assert not [f for f in os.listdir(os.path.dirname(out)) if f.startswith("celeris-movie-")]


def test_kept_check_names_crowded_classes_by_their_own_numbers(monkeypatch):
    """explain_kept matches the kept classes only; their crowded classes came back numbered among the kept ones (kept
    3, 7, 12 with 12 crowded: 'classes 3'), so the warning named another class."""
    from celeris import mapcheck

    def fake(vol, apix, C, capix, w, kept, **kw):
        n = len(C)
        out = dict(cc=[0.1] * n, cc_sphere=[0.1] * n, cc_nonradial=[0.1] * n, outside=[0.0] * (n - 1) + [0.9])
        return mapcheck.summarise(out, w, kept)

    monkeypatch.setattr(mapcheck, "explain_classes", fake)
    kept = np.zeros(14, bool)
    kept[[2, 6, 11]] = True
    out = mapcheck.explain_kept(None, 1.0, np.zeros((14, 4, 4)), 1.0, np.full(14, 10), kept)
    assert out["classes"] == [3, 7, 12] and out["crowded_classes"] == [12]


def test_epu_name_groups_keep_the_inputs_groups_without_epu_names():
    """beam_tilt_groups epu_name on micrograph names that are not EPU's: every particle went to one group 'other' (the
    first optics group's row applied to all); the input's optics groups are kept, as the log line says."""
    import pandas as pd

    from celeris.importparticles import _beam_tilt_groups

    class Src:
        N = 6
        optics_group = np.array([1, 1, 2, 2, 3, 3])
        parts = pd.DataFrame(dict(rlnOpticsGroup=optics_group))
        _extra_blocks = {"optics": pd.DataFrame(dict(rlnOpticsGroup=[1, 2, 3], rlnBeamTiltX=[0.1, 0.2, 0.3]))}

    mics = np.array([f"mic_{i:03d}.mrc" for i in range(6)])
    said = []
    g, rows, how = _beam_tilt_groups(Src(), mics, "epu_name", said.append)
    assert g.tolist() == [1, 1, 2, 2, 3, 3] and rows is None and said
    epu = np.array([f"FoilHole_1234567_Data_7654321_{c}_20240101_120000.mrc" for c in (11, 11, 22, 22, 33, 33)])
    g, rows, how = _beam_tilt_groups(Src(), epu, "epu_name", said.append)     # EPU names: their classes, as before
    assert g.tolist() == [1, 1, 2, 2, 3, 3] and [r["rlnOpticsGroupName"] for r in rows] == ["11", "22", "33"]


PDB_TWO_ASSEMBLIES = """\
REMARK 350 BIOMOLECULE: 1
REMARK 350 APPLY THE FOLLOWING TO CHAINS: A
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
REMARK 350   BIOMT1   2 -1.000000  0.000000  0.000000       10.00000
REMARK 350   BIOMT2   2  0.000000 -1.000000  0.000000        0.00000
REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000        0.00000
REMARK 350 BIOMOLECULE: 2
REMARK 350 APPLY THE FOLLOWING TO CHAINS: A
REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000       50.00000
REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000
REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000
ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00           C
END
"""


def test_pdb_assemblies_keep_their_own_operators(tmp_path):
    """PDB REMARK 350 numbers each biomolecule's BIOMT records from 1: the operators were kept in one dict by that
    number, so assembly 2's operator 1 replaced assembly 1's and assembly 1 was drawn with assembly 2's matrices."""
    pytest.importorskip("gemmi")
    from celeris import studio_symmetry as S
    p = tmp_path / "two.pdb"
    p.write_text(PDB_TWO_ASSEMBLIES, encoding="utf-8")

    class M:
        chain = np.array(["A"])

        def __len__(self):
            return 1

    d = S._pdb_meta(str(p))
    one = S._assembly_plan(d, "1", M())
    two = S._assembly_plan(d, "2", M())
    assert [c["t"].tolist() for c in one] == [[0, 0, 0], [10, 0, 0]] and one[0]["suffix"] == ""
    assert [c["t"].tolist() for c in two] == [[50, 0, 0]] and two[0]["suffix"] != one[1]["suffix"]


def test_deep2d_says_why_when_round_0_finds_no_good_class(tmp_path, monkeypatch):
    """Round 0 with no good class (every class a dot, or all alike so the 2-means split keeps none): the standard was
    learnt from nothing (NaN limits) and round 1 failed in the engine with 'no particles to classify'; it now stops at
    once and says what to do."""
    import pandas as pd
    import torch

    from celeris import deep2d

    class P:
        hard_pose = class_prior = False

    class Clf:
        N, p, _auto_hard, _auto_prior = 300, P(), True, True
        runs = []

        def run(self, active=None, **kw):
            self.runs.append(len(active))
            if not len(active):
                raise ValueError("no particles to classify (an empty selection)")

    def fake(clf, idx, K, *a, **kw):
        clf.run(active=idx)
        return pd.DataFrame(dict(particles=[100, 100, 100], conf=[0.5, 0.6, 0.7], res_A=[10.0, 12.0, 14.0],
                                 peak=[9.0, 9.0, 9.0])), np.zeros((3, 8, 8), np.float32)

    monkeypatch.setattr(deep2d, "_classify", fake)
    monkeypatch.setattr(deep2d, "_save", lambda *a: None)
    clf = Clf()
    clf.cls = torch.zeros(300, dtype=torch.int64)
    with pytest.raises(ValueError, match="good_classes"):
        deep2d.run_deep2d(clf, 3, str(tmp_path), log=lambda *a: None)
    assert clf.runs == [300] and clf._auto_hard                       # no further run; auto modes back
