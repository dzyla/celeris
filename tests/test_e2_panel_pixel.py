# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scripts/e2_panel.py's movie pixel and phase-plate facts (movie_pixel, facts_of_emdb): the pixel the EMPIAR set, the
frame size and the EMDB entry agree on. CPU only, no network.

    pytest -q tests/test_e2_panel_pixel.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import e2_panel as ep  # noqa: E402


def _emdb(mp, mode=None, plate=None):
    rec = {"film_or_detector_model": {"valueOf_": "GATAN K2 SUMMIT (4k x 4k)"}}
    if mode:
        rec["detector_mode"] = mode
    mic = {"image_recording_list": {"image_recording": [rec]}}
    if plate:
        mic["specialist_optics"] = {"phase_plate": plate}
    return {"map": {"pixel_spacing": {"x": {"valueOf_": str(mp), "units": "A"}}},
            "structure_determination_list": {"structure_determination": [{"microscopy_list": {"microscopy": [mic]}}]}}


def test_a_stated_phase_plate_and_a_binned_map():
    """Movies recorded in super-resolution and binned once to the listed pixel, micrographs and map binned again
    (1.053 A), a Volta plate the movie files do not mention: the listed pixel is the movies' (a refit at 2 x reads the
    defocus four times larger); the plate is a fact the config states."""
    f = ep.facts_of_emdb(_emdb(1.053, "SUPER-RESOLUTION", "VOLTA PHASE PLATE"))
    assert f == dict(map_pixel=1.053, detector_mode="SUPER-RESOLUTION", phase_plate="VOLTA PHASE PLATE")
    apix, bn, notes = ep.movie_pixel(0.5265, 3838, "MRC", f)
    assert (apix, bn) == (0.5265, 1) and "kept" in notes[0]


def test_a_binned_map_alone_keeps_the_listed_pixel():
    """Map pixel 2 x the EMPIAR one, physical-size frames, no super-resolution recording stated: a binned map (a hand
    processing of such an entry at the listed pixel matched the deposited model at 2.9 A); kept, and noted."""
    apix, bn, notes = ep.movie_pixel(0.4, 5760, "TIFF", ep.facts_of_emdb(_emdb(0.7999967)))
    assert (apix, bn) == (0.4, 1) and "kept" in notes[0]


def test_super_resolution_frames_and_agreeing_pixels_as_before():
    f = ep.facts_of_emdb(_emdb(1.048, "SUPER-RESOLUTION"))
    assert ep.movie_pixel(0.524, 7420, "TIFF", f)[:2] == (0.524, 2)        # listed super pixel, frames super: bin 2
    assert ep.movie_pixel(1.048, 7420, "TIFF", f)[:2] == (0.524, 2)        # listed physical pixel: half, bin 2
    apix, bn, notes = ep.movie_pixel(0.86, 5760, "TIFF", ep.facts_of_emdb(_emdb(0.86)))
    assert (apix, bn, notes) == (0.86, 1, [])
    assert ep.movie_pixel(0.68, 4096, "EER", ep.facts_of_emdb(_emdb(1.02)))[:2] == (0.68, 1)


def test_an_unreadable_emdb_record_changes_nothing():
    f = ep.facts_of_emdb({})
    assert f == dict(map_pixel=None, detector_mode=None, phase_plate=None)
    assert ep.movie_pixel(0.4, 5760, "TIFF", f) == (0.4, 1, [])


def test_a_map_only_as_good_as_its_envelope_is_not_correct():
    """The verdict's cap is 8 A: a wrong map of the particle's size and shape crosses map-model FSC 0.5 at 11-14 A,
    within the old 12 A cap and 2 x its reported resolution (9.43 A reported, 11.73 A against the model)."""
    assert ep._correct(dict(mm_fsc05_a=11.73, resolution_a=9.43)) is False
    assert ep._correct(dict(mm_fsc05_a=9.18, resolution_a=7.55)) is False
    assert ep._correct(dict(mm_fsc05_a=6.85, resolution_a=4.13)) is True
    assert ep._correct(dict(mm_fsc05_a=2.87, resolution_a=2.6)) is True
    assert ep._correct(dict(mm_fsc05_a=8.6, resolution_a=2.62)) is False      # > 2 x reported
    assert ep._correct(dict(resolution_a=3.0)) is None
