# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The discriminative boxer through persistence, suggestions and final output, using generated data only."""
import numpy as np
import pytest

from celeris import manualpick as mp, picking as pk
from scripts.picking.boxer_eval import APIX, DIAM, project


def test_corrected_boxer_train_suggest_and_finish(tmp_path):
    prj, mc, truth, wrong = project(tmp_path / "project", seed=0, n=3)
    job = mp.manualpick_job(prj, mc, mp.ManualPickSettings(diameter_a=DIAM, templates=3))
    for m in (1, 2):
        mp.set_picks(prj, job, f"mic{m}", picks=[[x, y, 0] for x, y in truth[m][:24]],
                     rejected=wrong[m].tolist(), state="reviewed")
    info = mp.train(prj, job, log=lambda *a: None)
    assert info["boxer"]["active"] and info["boxer"]["validation"]["ap"] > info["boxer"]["baseline"]["ap"]
    tm, ta = mp.templates_of(job)
    saved = mp.boxer_of(job, tm, ta, mp.load_state(job))
    assert saved is not None and len(saved["negatives"])
    assert mp.suggest(prj, job, stems=["mic3"], log=lambda *a: None) == ["mic3"]
    row = mp.micrographs(prj, job).iloc[2]
    suggestions = mp.suggestions(prj, job, row)
    mask = np.asarray(suggestions["ok"], bool) & (np.asarray(suggestions["score"]) >= info["threshold"])
    positions = np.asarray(suggestions["xy"])[mask]
    hits, found = pk.match(positions, truth[3], 0.3 * DIAM)
    assert hits.mean() > 0.85 and found.mean() > 0.9
    # Test the detector separately from optional density filters, as in the comparison experiment.
    mp.set_threshold(prj, job, power_hi=None, zone_dark=None, zone_mean=None, zone_carbon=False)
    mp.queue_run(prj, job)
    mp.run_manualpick(prj, job, log=lambda *a: None)
    # a micrograph picked by hand: its 24 picks as they are, the particles not clicked added, the removed ones left out
    first = prj.picks(job, 1)
    on = first["keep"].astype(bool)
    assert (first["source"][on] == 1).sum() == 24 and (first["manual"][on] > 0).sum() == 24
    hits, found = pk.match(first["xy_a"][on], truth[1], 0.3 * DIAM)
    assert on.sum() > 24 and hits.mean() > 0.85 and found.mean() > 0.9, (on.sum(), hits.mean(), found.mean())
    assert not pk.match(first["xy_a"], wrong[1], 0.3 * DIAM)[0].any()
    output = prj.picks(job, 3)
    kept = output["xy_a"][output["keep"].astype(bool)]
    hits, found = pk.match(kept, truth[3], 0.3 * DIAM)
    assert hits.mean() > 0.85 and found.mean() > 0.9
    # Losing a learned scoring model cannot silently apply its threshold to plain correlations.
    bundle = job.find("boxer.npz")
    with open(bundle, "rb") as f:
        content = f.read()
    with open(bundle, "wb") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError, match="Train again"):
        mp.boxer_of(job, tm, ta, mp.load_state(job))
    with open(bundle, "wb") as f:
        f.write(content)
    mp.set_settings(prj, job, diameter_a=DIAM + APIX)
    assert job.find("boxer.npz") is None
