# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/e2e_bench.py's config reading (normalise): other tools' key names mapped to the harness's, never over the
harness's own keys. CPU only, no project.

    pytest -q tests/test_e2e_bench_config.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import e2e_bench as eb  # noqa: E402

ACQ = dict(apix=1.0, kv=300.0, dose_total=50.0)


def test_entry_dict_does_not_become_the_name():
    # panel_run.entry_cfg: name "EMPIAR-10671" and an "entry" dict of facts; the record's dataset was the dict
    c = eb.normalise(dict(name="EMPIAR-10671", movies="/m/*.tif", acquisition=ACQ, diameter_a=100,
                          entry=dict(id="10671", case="small membrane protein")))
    assert c["name"] == "EMPIAR-10671"
    assert c["entry"]["id"] == "10671"


def test_aliases_still_map_when_the_key_is_absent():
    c = eb.normalise(dict(entry="EMPIAR-10025", movie_glob="/m/*.mrc", pixel_size=0.66, voltage=300, dose=53,
                          diameter=160, symmetry="D7"))
    assert c["name"] == "EMPIAR-10025" and c["movies"] == "/m/*.mrc" and c["sym"] == "D7"
    assert c["acquisition"]["apix"] == 0.66 and c["diameter_a"] == 160


def test_alias_does_not_replace_the_harness_key():
    c = eb.normalise(dict(name="A", id="10031", movies="/m/*.mrcs", acquisition=ACQ, diameter_a=90))
    assert c["name"] == "A"


def test_template_hand_is_kept_for_tiff_movies():
    # a map reconstructed at TemplateMatch poses has the template's hand whatever the micrographs' orientation (a
    # projection does not fix the hand: a mirrored template matches the same picks at mirrored poses). Flipping the
    # template for TIFF movies made every template-route map mirrored against the deposited model (measured: the
    # same movies gave the model's hand with the template as made, the mirror hand with it flipped)
    c = eb.normalise(dict(name="x", movies="/m/*_Fractions.tif", acquisition=ACQ, diameter_a=100))
    assert eb.template_flip(c, {}) is False
    assert eb.template_flip(c, dict(flip_hand="auto")) is False
    assert eb.template_flip(c, dict(flip_hand=True)) is True


def _movies(d, n=3):
    os.makedirs(d, exist_ok=True)
    out = []
    for i in range(n):
        p = os.path.join(d, f"m{i}_Fractions.tif")
        with open(p, "wb") as f:
            f.write(b"x")
        out.append(p)
    return out


def test_movies_without_the_marker_are_never_deleted(tmp_path):
    # delete_movies_after_motion on a config rerun against the original data: no marker, nothing deleted
    files = _movies(str(tmp_path / "set" / "Data"))
    n, why = eb.delete_scratch_movies(str(tmp_path / "set" / "*" / "*_Fractions.tif"))
    assert n == 0 and eb.SCRATCH_MARKER in why
    assert all(os.path.exists(f) for f in files)


def test_marked_scratch_copy_is_deleted(tmp_path):
    files = _movies(str(tmp_path / "copy" / "Data"))
    open(os.path.join(tmp_path, "copy", "Data", eb.SCRATCH_MARKER), "w", encoding="utf-8").close()
    # one folder of two without the marker keeps every movie
    other = _movies(str(tmp_path / "copy" / "Data2"))
    n, why = eb.delete_scratch_movies(str(tmp_path / "copy" / "*" / "*_Fractions.tif"))
    assert n == 0 and "Data2" in why
    assert all(os.path.exists(f) for f in files + other)
    # every folder marked: all deleted, the marker kept
    open(os.path.join(tmp_path, "copy", "Data2", eb.SCRATCH_MARKER), "w", encoding="utf-8").close()
    n, why = eb.delete_scratch_movies(str(tmp_path / "copy" / "*" / "*_Fractions.tif"))
    assert why == "" and n == len(files + other)
    assert not any(os.path.exists(f) for f in files + other)
    assert os.path.exists(os.path.join(tmp_path, "copy", "Data", eb.SCRATCH_MARKER))


def test_symlinked_movies_are_never_deleted(tmp_path):
    # a link farm into the original tree, even with the marker written in the scratch folder
    originals = _movies(str(tmp_path / "orig"))
    d = tmp_path / "links"
    d.mkdir()
    for f in originals:
        os.symlink(f, os.path.join(d, os.path.basename(f)))
    open(os.path.join(d, eb.SCRATCH_MARKER), "w", encoding="utf-8").close()
    n, why = eb.delete_scratch_movies(str(d / "*_Fractions.tif"))
    assert n == 0 and "symlink" in why
    # one link among regular files keeps them all
    with open(os.path.join(d, "m9_Fractions.tif"), "wb") as f:
        f.write(b"x")
    n, why = eb.delete_scratch_movies(str(d / "*_Fractions.tif"))
    assert n == 0 and "symlink" in why and os.path.exists(os.path.join(d, "m9_Fractions.tif"))
    # a symlinked movies folder pointing at the original, marker included, is refused too
    open(os.path.join(tmp_path, "orig", eb.SCRATCH_MARKER), "w", encoding="utf-8").close()
    os.symlink(str(tmp_path / "orig"), str(tmp_path / "dirlink"))
    n, why = eb.delete_scratch_movies(str(tmp_path / "dirlink" / "*_Fractions.tif"))
    assert n == 0 and "symlink" in why
    assert all(os.path.exists(f) for f in originals)
    assert all(os.path.islink(os.path.join(d, os.path.basename(f))) for f in originals)
