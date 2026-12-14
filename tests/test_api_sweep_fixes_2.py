# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""API edge-case regression tests (quick, CPU)."""
import numpy as np


def test_ion_waters_are_not_water_problems():
    """A Mg2+'s first-shell waters (~2.1 A) are not 'not a water there' (water_contacts leaves ions out); a water 2.1 A
    from a carbon still is."""
    from celeris import modelgeom as mg
    from celeris import modelval as mv
    xyz = np.array([[0, 0, 0], [2.1, 0, 0], [0, 2.1, 0], [10, 10, 10], [12.1, 10, 10]], float)
    m = mv.Model(xyz=xyz, element=np.array(["MG", "O", "O", "C", "O"]), b=np.full(5, 20.0), occ=np.ones(5),
                 name=np.array(["MG", "O", "O", "C1", "O"]), resname=np.array(["MG", "HOH", "HOH", "XYZ", "HOH"]),
                 chain=np.array(["A"] * 5), resseq=np.array(["501", "601", "602", "700", "603"]), het=np.ones(5, bool))
    g = mg.geometry(m)
    wc = dict(zip(map(str, g["key"]), g["water_close"]))
    assert np.isnan(wc["A:601:HOH"]) and np.isnan(wc["A:602:HOH"])
    assert wc["A:603:HOH"] == 2.1


def test_methods_table_does_not_state_a_legacy_sharpen_cutoff_as_resolution(tmp_path):
    """methods.md's Final results row reads the map's resolution as the Report page and Table 1 do (_map_resolution):
    a legacy Sharpen with a low-pass override recorded only the filter cutoff in resolution_a."""
    from celeris.project import Project
    from celeris.report import project_report
    p = Project(str(tmp_path / "prj"))
    r = p.new_job("Refine3D", dict(sym="C1"), [], "r")
    p.set_status(r, "finished", dict(particles=1000, resolution_solvent_mask_a=3.6))
    sh = p.new_job("Sharpen", dict(refine=r.id, resolution_a=8.25), [r], "sh")
    p.set_status(sh, "finished", dict(resolution_a=8.25, b_factor=-60.0))
    p.mark_final(sh)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    row = next(ln for ln in text.splitlines() if ln.startswith(f"| {sh.name} |"))
    assert "8.25" not in row and "-60" in row


def test_tomo_helical_search_on_joined_halves(monkeypatch):
    """helical_impose(search=True, joined=True) (the locked first iterations): one search on the mean of the halves, both
    given its result; its placeholder for the second half had no score and the scores' list raised KeyError."""
    from types import SimpleNamespace
    import torch
    from celeris import helical as hx
    from celeris.tomo_refine_terms import helical_impose
    calls = []

    def refine(vol, apix, rise, twist, *a, **kw):
        calls.append((rise, twist))
        return dict(rise_a=7.01, twist_deg=30.02, score=0.81, score_start=0.8, seconds=1.0, at_bound=["rise"])
    monkeypatch.setattr(hx, "refine_symmetry", refine)
    monkeypatch.setattr(hx, "symmetrize_reported", lambda r_, *a, **kw: r_)
    monkeypatch.setattr(hx.symmetrize_helical, "last_dihedral_axis", None, raising=False)

    class V:
        def __init__(self):
            self.x = torch.zeros(4, 4, 4)

        def real(self):
            return self.x

        def set_real(self, x):
            self.x = x
    hel = SimpleNamespace(bounds=lambda: ((6.5, 7.5), (29.0, 31.0)), z_percentage=0.3, halves_sym=[(7.0, 30.0)] * 2,
                          sym="C1", inner_a=0.0, outer_a=0.0, search_rise_frac=0.02, search_twist_deg=1.0,
                          dihedral_axes=[None, None], bound_recent=[], at_bound=[], last_scores=None)
    helical_impose([V(), V()], hel, 1.0, search=True, joined=True, log=lambda *a: None)
    assert len(calls) == 1 and hel.halves_sym == [(7.01, 30.02)] * 2
    assert hel.last_scores == [dict(score=0.81, score_start=0.8)] * 2 and hel.at_bound == ["rise"]


def test_fetch_emdb_with_one_half_map(tmp_path, monkeypatch):
    """VolumeTools fetch_emdb: half maps are optional downloads, so half map 2 may fail while 1 arrives; the job then
    keeps the map without half maps (a warning) instead of failing on half2 (KeyError) after the download."""
    from celeris import jobs, voltools
    from celeris.maputil import write_mrc
    from celeris.project import Project
    v = np.random.default_rng(0).normal(size=(24, 24, 24)).astype(np.float32)

    def fake_emdb(eid, out_dir, halves=True, log=print, **kw):
        import os
        os.makedirs(out_dir, exist_ok=True)
        for name in (f"emd_{eid}.mrc", f"emd_{eid}_half_map_1.mrc"):
            write_mrc(os.path.join(out_dir, name), v, 2.0)
        return dict(emdb_id=eid, files={})
    monkeypatch.setattr(voltools, "fetch_emdb", fake_emdb)
    p = Project(str(tmp_path / "prj"))
    j = jobs.new_job(p, "VolumeTools", {}, dict(operation="fetch_emdb", emdb_id="1234"))
    s = jobs.registry()["VolumeTools"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert s["half_maps"] is False and any("one half map" in w for w in s["warnings"])
    assert j.find("map_nomask.mrc") and not j.find("half1_unfil.mrc")
