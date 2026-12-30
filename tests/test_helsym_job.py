# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalSymmetry (helsymjob.py), "Helical symmetry": one job for the layer lines of filament segments, the scan of
their 2D class averages and the search of a map, the methods of the earlier HelicalIndex, HelicalScan and
HelicalSearch job types. Each method gives the numbers its earlier type gives with the same settings (the job calls
the same code); the routes segments (layer lines + scan), map (search, with and without its own layer lines) and
segments + map (the segments' layer-line candidates scored in the map search) on synthetic helices; the job holds
"helix" only once chosen or, with a map searched, its best family, and "map" only when it searched a map; jobs of the
three earlier types still feed the `helix` input of a refinement. CPU, ~2-3 min.

    pytest -q tests/test_helsym_job.py
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import fidelity_project as fp                      # noqa: E402
from test_helscan import APIX, BOX, RISE, TWIST, _classes, _truth_ok      # noqa: E402
from test_helsearch import CASES, _map            # noqa: E402
from test_helindex import _segments                 # noqa: E402

from celeris import helindexjob as hj               # noqa: E402
from celeris import helspectra as hs                # noqa: E402
from celeris import helsymjob as hy                 # noqa: E402
from celeris import jobinputs, jobs, jobspec, uimeta     # noqa: E402
import torch                                        # noqa: E402

QUIET = dict(log=lambda *a: None)
SEG = dict(rise_min_a=9.0, rise_max_a=15.0, twist_min_deg=60.0, twist_max_deg=100.0, point_group="C1")
MAPC = CASES["22/60 C3"]
MAPS = dict(axis="z", maps=1, halves=False, model_score=False, point_group=MAPC["sym"], **MAPC["s"])


def _run(prj, t, ins, settings):
    j = jobs.new_job(prj, t, ins, settings)
    s = jobs.registry()[t].run(prj, j, **QUIET)
    return prj.job(j.id), s


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    """A filament Class2D (12 class averages of a C1 helix, 12 A / 77.7 deg, with stored spectra: test_helscan's),
    a filament Class2D of one class whose layer lines index (a C3 helix, 12 A / 30 deg: test_helindex_job's) and a map
    file of a C3 helix (22 A / 60 deg: test_helsearch's)."""
    root = tmp_path_factory.mktemp("hsym")
    P = fp.build(root / "prj")
    prj = P["prj"]
    n, k = 60, 12
    ex = prj.new_job("Extract", dict(picks=P["ex"].params["picks"], micrographs=P["ex"].params["micrographs"],
                                     box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=100.0, dark=True),
                     [P["ex"]], "fil")
    prj.table(ex, "particles").write(dict(uid=np.arange(n, dtype=np.int64), x_a=np.arange(n, dtype=np.float32) * 300,
                                          y_a=np.zeros(n, np.float32), psi_prior_deg=np.zeros(n, np.float32),
                                          filament_id=1 + np.arange(n) // 10), np.ones(n, np.uint32))
    prj.set_status(ex, "finished", dict(particles=n, box=BOX, apix=APIX, box_a=BOX * APIX))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=k), [ex],
                     "fil")
    prj.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=(np.arange(n) % k).astype(np.int16)),
                                     np.ones(n, np.uint32))
    avg = _classes(RISE, TWIST, 1, n=k)
    ps = hs.spectra_of_images(avg, BOX, hs.PAD)
    res = hs._result("class2d", np.concatenate([ps.mean(0)[None], ps]), np.concatenate([ps.mean(0)[None], ps]),
                     np.concatenate([avg.mean(0)[None], avg]), [n] + [n // k] * k, APIX, BOX, hs.PAD,
                     list(range(k + 1)), [0.0] * (k + 1), job=c2.name)
    hs.save(c2.out(hs.FILE), res)
    prj.write_mrc(c2.out("classes.mrcs"), avg.astype(np.float32), APIX)
    prj.set_status(c2, "finished", dict(particles=n, classes=k))
    import mrcfile
    path = str(root / "helix.mrc")
    with mrcfile.new(path) as m:
        m.set_data(_map(MAPC).cpu().numpy().astype(np.float32))
        m.voxel_size = MAPC["apix"]
    # the layer-line case: segments of a C3 helix of blobs, one class, spectra stored as a Class2D stores them
    LB, LA, ni = 160, 2.0, 60
    exi = prj.new_job("Extract", dict(picks=P["ex"].params["picks"], micrographs=P["ex"].params["micrographs"],
                                      box=LB, out_apix=LA, box_a_used=LB * LA, particle_a=150.0, dark=True),
                      [P["ex"]], "fil_ll")
    prj.table(exi, "particles").write(dict(uid=np.arange(ni, dtype=np.int64), x_a=np.arange(ni, dtype=np.float32) * 300,
                                           y_a=np.zeros(ni, np.float32), psi_prior_deg=np.zeros(ni, np.float32),
                                           filament_id=1 + np.arange(ni) // 10), np.ones(ni, np.uint32))
    prj.set_status(exi, "finished", dict(particles=ni, box=LB, apix=LA, box_a=LB * LA))
    c2i = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=exi.id, n_classes=1),
                      [exi], "fil_ll")
    prj.table(c2i, "particles").write(dict(uid=np.arange(ni, dtype=np.int64), cls=np.zeros(ni, np.int16)),
                                      np.ones(ni, np.uint32))
    segs = _segments(12.0, 30.0, 3, [(60.0, 0, 0), (35.0, 20, 3)], ni, LB, LA, 3.0, 1.0)
    rr = np.hypot(*np.meshgrid(np.arange(LB) - LB // 2, np.arange(LB) - LB // 2))
    segs = (torch.as_tensor(segs) * torch.as_tensor(np.clip((0.48 * LB - rr) / 8, 0, 1))).numpy()
    psi, av = hs.spectra_of_images(segs, LB, hs.PAD).mean(0), segs.mean(0)
    pss = hs.spectra_of_images(av[None], LB, hs.PAD)[0]
    hs.save(c2i.out(hs.FILE), hs._result("class2d", np.stack([psi, psi]), np.stack([pss, pss]), np.stack([av, av]),
                                          [ni, ni], LA, LB, hs.PAD, [0, 1], [0.0, 0.0], job=c2i.name))
    prj.write_mrc(c2i.out("classes.mrcs"), av[None].astype(np.float32), LA)
    prj.set_status(c2i, "finished", dict(particles=ni, classes=1))
    P.update(fex=ex, fc2=c2, fc2i=c2i, map_path=path)
    return P


def test_scan_window():
    """The signed twist window as the scan's |twist| range; the stated point group goes to every route (layer lines
    and the scan read a Dn as its Cn), C1 unless stated, and none of them searches it."""
    assert hy.scan_twist(-180, 180) == (0.0, 180.0) and hy.scan_twist(60, 100) == (60.0, 100.0)
    assert hy.scan_twist(-100, -60) == (60.0, 100.0) and hy.scan_twist(-30, 90) == (0.0, 90.0)
    s = hy.HelicalSymmetrySettings()
    assert (hy.index_settings(s).point_group, hy.scan_settings(s).point_group,
            hy.search_settings(s).point_group) == ("C1", "C1", "C1")
    assert hy._cn_group("D3") == "C3"
    with pytest.raises(ValueError, match="not searched"):
        hy._cn_group("search")
    d3 = hy.HelicalSymmetrySettings(point_group="D3")
    assert (hy.index_settings(d3).point_group, hy.scan_settings(d3).point_group) == ("C3", "C3")
    assert hy.search_settings(hy.HelicalSymmetrySettings(point_group="D3")).point_group == "D3"


def test_segments_route_gives_the_index_and_scan_numbers(P):
    """Segments alone: the layer lines and the scan, each with the candidates its earlier job type lists with the same
    settings; nothing held until the user chooses; then a refinement takes it."""
    prj = P["prj"]
    j, s = _run(prj, "HelicalSymmetry", {"segments": P["fc2"].id}, dict(SEG))
    assert s["routes"] == ["layer_lines", "scan"] and j.status == "finished"
    for f in (hs.FILE, hj.INDEX_FILES["segments"], "helscan_candidates.json", "helscan_landscape.npz",
              "helscan_landscape.png"):
        assert j.find(f), f
    assert not j.find("map.mrc") and "map" not in jobinputs.holds(prj, j) and "helix" not in jobinputs.holds(prj, j)
    _, si = _run(prj, "HelicalIndex", {"segments": P["fc2"].id}, dict(rise_min_a=9.0, rise_max_a=15.0, point_group="C1"))
    assert s["layer_lines"]["candidates"] == si["candidates"]
    _, sc = _run(prj, "HelicalScan", {"segments": P["fc2"].id}, dict(SEG))
    assert s["scan"]["candidates"] == sc["candidates"] and s["scan"]["candidates"]
    with open(j.find("helscan_candidates.json"), encoding="utf-8") as fh:
        assert _truth_ok(json.load(fh)["candidates"], RISE, TWIST, 1)["rank"] == 1
    assert {r["route"] for r in s["candidates"]} == {"scan"} | ({"layer_lines"} if si["candidates"] else set())
    assert "not chosen" in jobs.registry()["HelicalSymmetry"].key(s)
    with pytest.raises(ValueError, match="choose a symmetry on"):
        jobs.new_job(prj, "Refine3D", {"particles": P["fex"].id, "helix": j.id})
    best = s["scan"]["candidates"][0]
    out = hj.choose(prj, j.id, best["rise_a"], best["twist_deg"], best["sym"], source="scan #1")
    j = prj.job(j.id)
    assert not out["copied"] and "helix" in jobinputs.holds(prj, j) and hj.segment_particles(prj, j) == P["fex"].id
    assert not any(hj.NOTHING_CHOSEN in w for w in prj.summary_of(j)["warnings"])
    r = jobs.new_job(prj, "Refine3D", {"particles": P["fex"].id, "poses": "none", "helix": j.id},
                     dict(helical_start="lattice"))
    assert (r.params["helical_rise_a"], r.params["helical_twist_deg"]) == (best["rise_a"], best["twist_deg"])
    prj.set_status(r, "cancelled")
    # the viewer reads this job's own spectra; the API's state answers from its layer-line part
    assert [v["tag"] for v in hs.state(prj, j.id)["variants"]] == ["segments"]
    nxt = jobinputs.suggest_next(prj, P["fc2"].id)
    assert any(x["type"] == "HelicalSymmetry" and x["inputs"] == {"segments": P["fc2"].id} for x in nxt), nxt


def test_layer_lines_of_segments(P):
    """Segments whose layer lines index (one class average: the scan is turned off): the layer lines' candidates are
    HelicalIndex's with the same settings, the truth among the first, and the merged table lists them with their
    route."""
    prj = P["prj"]
    ll = dict(rise_min_a=8.0, rise_max_a=16.0, point_group="C3")
    j, s = _run(prj, "HelicalSymmetry", {"segments": P["fc2i"].id}, dict(ll, scan="off"))
    _, si = _run(prj, "HelicalIndex", {"segments": P["fc2i"].id}, dict(ll))
    assert s["routes"] == ["layer_lines"] and s["layer_lines"]["candidates"] == si["candidates"]
    assert any(r["sym"] == "C3" and abs(r["rise_a"] - 12.0) < 0.15 and abs(abs(r["twist_deg"]) - 30.0) < 0.5
               and r["rank"] <= 3 for r in si["candidates"]), si["candidates"][:5]
    assert s["candidates"] and {r["route"] for r in s["candidates"]} == {"layer_lines"}


def test_map_route_gives_the_search_numbers(P):
    """A map alone, its layer lines off: the map search's candidates and best are HelicalSearch's with the same
    settings; the job holds the map and its best family as the helix; with its layer lines on (the default, the job
    the next-step suggestions start), the index's map is layer_lines_map.mrc beside the search's aligned.mrc, and the
    map's layer lines are shown only: they seed nothing, so the search's numbers are still HelicalSearch's."""
    prj = P["prj"]
    j, s = _run(prj, "HelicalSymmetry", {}, dict(MAPS, map_path=P["map_path"], map_layer_lines=False))
    _, sr = _run(prj, "HelicalSearch", {}, dict(MAPS, map_path=P["map_path"]))
    assert s["routes"] == ["map_search"]
    ms = s["map_search"]
    for k in ("rise_a", "twist_deg", "helical_sym", "candidates", "symmetry_cc"):
        assert ms[k] == sr[k], k
    assert (s["rise_a"], s["twist_deg"], s["helical_sym"]) == (sr["rise_a"], sr["twist_deg"], sr["helical_sym"])
    assert abs(s["rise_a"] - MAPC["rise"]) < 0.1 and s["helical_sym"] == "C3"
    assert {"map", "helix"} <= set(jobinputs.holds(prj, j)) and j.find("map.mrc") and j.find("candidates.json")
    assert hj.chosen_of(j)["sym"] == "C3" and hj.chosen_only(j) is None      # held, not chosen
    assert "HelicalSymmetry" in uimeta.MAP_JOBS
    sug = [x for x in jobinputs.suggest_next(prj, j.id) if x["type"] == "Refine3D"]
    assert sug and sug[0]["inputs"] == {"reference": j.id, "helix": j.id}
    j2, s2 = _run(prj, "HelicalSymmetry", {}, dict(MAPS, map_path=P["map_path"]))
    assert s2["routes"] == ["layer_lines", "map_search"]
    assert j2.find(hy.LAYER_LINES_MAP) and j2.find("aligned.mrc") and j2.find(hs.MAP_FILE)
    assert j2.find(hj.INDEX_FILES["map"])
    ms2 = s2["map_search"]
    for k in ("rise_a", "twist_deg", "helical_sym", "candidates", "symmetry_cc"):
        assert ms2[k] == sr[k], k
    assert "index" not in ms2
    with open(j2.find("candidates.json"), encoding="utf-8") as fh:
        d2 = json.load(fh)
    assert not d2.get("index") and not d2.get("index_info")
    assert abs(s2["rise_a"] - MAPC["rise"]) < 0.1 and s2["helical_sym"] == "C3"


def test_segments_and_map_seed_the_search(P):
    """Segments and a map: the segments' layer-line candidates are scored on the map (the table a HelicalSearch with
    a HelicalIndex as its index showed), and a later job takes this one as its index input."""
    prj = P["prj"]
    j, s = _run(prj, "HelicalSymmetry", {"segments": P["fc2i"].id},
                dict(MAPS, map_path=P["map_path"], map_layer_lines=False, scan="off", index_candidates=3))
    assert s["routes"] == ["layer_lines", "map_search"]
    with open(j.find("candidates.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    assert d.get("index"), "the layer-line candidates were scored on the map"
    j2, s2 = _run(prj, "HelicalSymmetry", {"index": j.id}, dict(MAPS, map_path=P["map_path"], map_layer_lines=False))
    with open(j2.find("candidates.json"), encoding="utf-8") as fh:
        assert json.load(fh).get("index")
    assert j.id in json.loads(prj.jobs().set_index("id").loc[j2.id, "inputs"])


def test_a_failing_segments_index_is_a_warning_before_a_map_search(P, monkeypatch):
    """Segments + a map (Live's route: the 2D stage as the segments, then_refine auto): the segments' layer lines
    failing (no stored spectra, a read error) is a warning and the map search runs, as with a HelicalSearch whose index
    input failed; segments alone still fail."""
    prj = P["prj"]

    def boom(*a, **k):
        raise ValueError("no helical power spectra")
    monkeypatch.setattr(hj, "index_segments", boom)
    j, s = _run(prj, "HelicalSymmetry", {"segments": P["fc2i"].id},
                dict(MAPS, map_path=P["map_path"], map_layer_lines=False, scan="off"))
    assert j.status == "finished" and s["routes"] == ["map_search"]
    assert any("segments were not indexed" in w for w in s["warnings"]), s["warnings"]
    assert abs(s["rise_a"] - MAPC["rise"]) < 0.1 and s["helical_sym"] == "C3"
    j2 = jobs.new_job(prj, "HelicalSymmetry", {"segments": P["fc2i"].id}, dict(scan="off"))
    with pytest.raises(ValueError, match="no helical power spectra"):
        jobs.registry()["HelicalSymmetry"].run(prj, j2, **QUIET)
    prj.set_status(j2, "cancelled")


def test_a_failing_index_input_keeps_the_own_seeds(P, monkeypatch):
    """Segments + a map + an index input whose files cannot be read: a warning for the index input, and the
    segments' own layer-line candidates are still scored on the map (one try
    around both lost them too)."""
    from celeris import helsearch as hse
    prj = P["prj"]
    old = prj.new_job("HelicalIndex", {}, [], "unreadable")
    prj.set_status(old, "finished", dict(candidates=[]))

    def boom(*a, **k):
        raise OSError("helical_index_segments.json: unreadable")
    monkeypatch.setattr(hse, "index_seeds", boom)
    j, s = _run(prj, "HelicalSymmetry", {"segments": P["fc2i"].id, "index": old.id},
                dict(MAPS, map_path=P["map_path"], map_layer_lines=False, scan="off", index_candidates=3))
    assert any("index input's candidates were not used" in w for w in s["warnings"]), s["warnings"]
    assert not any("segments' layer-line candidates" in w for w in s["warnings"])
    with open(j.find("candidates.json"), encoding="utf-8") as fh:
        assert json.load(fh).get("index"), "the segments' own candidates were scored on the map"


def test_refusals(P):
    prj = P["prj"]
    with pytest.raises(ValueError, match="give the filament segments"):
        jobs.new_job(prj, "HelicalSymmetry", {}, {})
    with pytest.raises(ValueError, match="the scan scores 2D class averages"):
        jobs.new_job(prj, "HelicalSymmetry", {"segments": P["fex"].id}, dict(scan="on"))
    with pytest.raises(ValueError, match="then_refine"):
        jobs.new_job(prj, "HelicalSymmetry", {"segments": P["fc2"].id}, dict(then_refine="auto"))
    with pytest.raises(ValueError, match="neither searched nor indexed"):
        jobs.new_job(prj, "HelicalSymmetry", {}, dict(map_path=P["map_path"], map_search=False,
                                                       map_layer_lines=False))
    with pytest.raises(ValueError, match="index takes HelicalSymmetry/HelicalIndex jobs"):
        jobs.new_job(prj, "HelicalSymmetry", {"segments": P["fc2"].id, "index": P["fc2"].id}, {})
    with pytest.raises(ValueError, match="no filament segments"):
        jobs.new_job(prj, "HelicalSymmetry", {"segments": P["c2"].id}, {})
    # an extraction: the layer lines run, the scan (automatic) does not
    j = jobs.new_job(prj, "HelicalSymmetry", {"segments": P["fex"].id}, {})
    assert not hy._scan_wanted(hy.HelicalSymmetrySettings(), P["fex"])
    prj.set_status(j, "cancelled")


def test_old_jobs_still_feed_helix(tmp_path):
    """Jobs of the three earlier types (hidden from the New job list, still registered) hold and give their symmetry
    as before: a choice on a HelicalIndex / HelicalScan, a HelicalSearch's best family; a Refine3D made with each gets
    its values; the helix chooser lists them beside a HelicalSymmetry."""
    d = fp.build(tmp_path / "prj")
    prj, r3 = d["prj"], d["r3"]
    old = {}
    for t, summ in (("HelicalIndex", dict(chosen=dict(rise_a=4.75, twist_deg=-1.1, sym="C1", source="typed"))),
                    ("HelicalScan", dict(chosen=dict(rise_a=5.06, twist_deg=101.2, sym="C1", source="scan #1"))),
                    ("HelicalSearch", dict(rise_a=1.3998, twist_deg=-22.036, helical_sym="C1", candidates=[]))):
        j = prj.new_job(t, {}, [], t.lower())
        prj.set_status(j, "finished", summ)
        old[t] = prj.job(j.id)
        assert t in uimeta.HIDDEN and t in jobs.registry()
    want = dict(HelicalIndex=(4.75, -1.1), HelicalScan=(5.06, 101.2), HelicalSearch=(1.3998, -22.036))
    for t, j in old.items():
        assert "helix" in jobinputs.holds(prj, j), t
        r = jobs.new_job(prj, "Refine3D", {"particles": r3.id, "helix": j.id}, {})
        assert (r.params["helical_rise_a"], r.params["helical_twist_deg"], r.params["helical_sym"]) == \
            (*want[t], "C1"), t
        assert r.params["helix"] == j.id
    hy_none = prj.new_job("HelicalSymmetry", {}, [], "none")
    prj.set_status(hy_none, "finished", dict(routes=["layer_lines"], candidates=[]))
    assert "helix" not in jobinputs.holds(prj, prj.job(hy_none.id))
    assert "map" not in jobinputs.holds(prj, prj.job(hy_none.id))
    ids = {c["id"] for c in jobinputs.candidates(prj, "Refine3D", "helix")}
    assert {j.id for j in old.values()} <= ids and hy_none.id not in ids
    assert "HelicalSymmetry" not in uimeta.HIDDEN
