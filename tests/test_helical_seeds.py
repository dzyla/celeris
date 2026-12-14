# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several random starts of a helical refinement from a cylinder (jobs._seed_report, Refine3D helical_start_seeds): the
starts' maps compared after alignment and the warning when two fit equally well but disagree. CPU-quick (box 48);
the refinement itself (refine_particles seed_starts) is in tests/test_helical_refine.py."""
import numpy as np
import torch

from celeris import gpu
from celeris import helical as hx
from celeris.jobs import _seed_report, Refine3DSettings

BOX, APIX, RISE, TWIST = 48, 4.0, 22.0, 60.0
QUIET = lambda *a: None


def _hel():
    return hx.HelicalRefine(RISE, TWIST, outer_a=60.0, z_percentage=0.5, lock_iters=8, lock_res_a=12.0)


def _maps():
    dev = gpu.default()
    pts = np.array([[38.0, 0.0, 0.0], [30.0, 12.0, 6.0], [24.0, -10.0, 3.0]])
    zr = (-0.5 * BOX * APIX, 0.5 * BOX * APIX)
    a = hx.points_to_map(hx.helix_points(RISE, TWIST, pts, zr, "C1"), BOX, APIX, 6.0, dev=dev)
    c, s_ = np.cos(np.radians(130.0)), np.sin(np.radians(130.0))
    turned = pts @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]).T * np.array([1.0, -1.0, -1.0]) + [0.0, 0.0, 7.0]
    same = hx.points_to_map(hx.helix_points(RISE, TWIST, turned, zr, "C1"), BOX, APIX, 6.0, dev=dev)
    # (the same lattice in another frame: turned about the axis, the other way up and slid by a third of a rise along
    # it - a random start's freedom; with discrete subunits a fraction of a rise is not a turn)
    other = hx.points_to_map(hx.helix_points(RISE, TWIST, np.array([[20.0, 0.0, 10.0], [44.0, 20.0, -6.0]]),
                                             (-0.5 * BOX * APIX, 0.5 * BOX * APIX), "C1"), BOX, APIX, 6.0, dev=dev)
    return a.cpu(), same.cpu(), other.cpu()


def _trials(fits, maps, chosen):
    return [dict(fit=f, map=m, chosen=i == chosen, seconds=1.0 + i) for i, (f, m) in enumerate(zip(fits, maps))]


def test_seed_report_compares_the_starts_maps():
    a, same, other = _maps()
    dev = gpu.default()
    out, warns = _seed_report(_trials([0.73, 0.731, 0.68], [same, a, other], 1), [0, 1, 2], _hel(), BOX, APIX, dev,
                              log=QUIET)
    assert out["n"] == 3 and out["chosen_seed"] == 1 and out["lock_res_a"] == 12.0
    rows = {r["seed"]: r for r in out["starts"]}
    assert rows[1]["chosen"] and "fsc" not in rows[1]
    assert rows[0]["fsc"] > 0.9, rows                       # the same lattice in another frame
    assert rows[2]["fsc"] < 0.5, rows                       # another one
    assert out["agree"] == 1 and not warns                  # the different start fits clearly worse: no warning


def test_seed_report_warns_when_equal_fits_disagree():
    a, same, other = _maps()
    out, warns = _seed_report(_trials([0.731, 0.7305], [a, other], 0), [5, 6], _hel(), BOX, APIX, gpu.default(),
                              log=QUIET)
    assert out["agree"] == 0 and len(warns) == 1 and "seeds 5 and 6" in warns[0], warns


def test_start_seeds_setting():
    s = Refine3DSettings()
    assert s.helical_start_seeds == 0                       # auto: 3 from a cylinder, 1 from the lattice
