# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HeteroRefine's helical classes store one rise / twist / point group / diameter per class (lists in job.json) and a
helical record per class in the summary: every job that reads another job's helical settings takes them through
helparams, for the class it works on. Each test below failed before ("float() argument must be ... not 'list'", or a
per-class record read as none)."""
from types import SimpleNamespace

import numpy as np
import pytest

from celeris import helparams as hp
from celeris.maputil import write_mrc
from celeris.project import Project

from test_job_inputs import P  # noqa: F401 - the fixture

BOX, APIX = 24, 2.0
HR_PARAMS = dict(helical_rise_a=[4.75, 4.82], helical_twist_deg=[-1.2, -0.9], helical_sym=["C1", "C2"],
                 helical_outer_a=[30.0, 40.0], references=["lattice", "lattice"])
HR_RECORD = dict(z_percentage=0.3, unit="filament", search=True, classes=[
    dict(given=dict(rise_a=4.75, twist_deg=-1.2), sym="C1", outer_diameter_a=30.0, rise_a=4.751, twist_deg=-1.21),
    dict(given=dict(rise_a=4.82, twist_deg=-0.9), sym="C2", outer_diameter_a=40.0, rise_a=4.819, twist_deg=-0.91)])
TABLE = [dict(cls=1, particles=10, share=0.25, resolution_a=6.0), dict(cls=2, particles=30, share=0.75, resolution_a=5.0)]


def _hetero(prj, record=True, label="het"):
    """A finished helical HeteroRefine of two classes: per-class settings, maps, and (record) the per-class summary
    record of its refined screws."""
    j = prj.new_job("HeteroRefine", dict(HR_PARAMS), [], label)
    g = np.linspace(-1, 1, BOX, dtype=np.float32)
    r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    v = np.exp(-(r / 0.4) ** 2).astype(np.float32)
    for k in (1, 2):
        for nm in ("map", "map_nomask", "half1_unfil", "half2_unfil"):
            write_mrc(j.out(f"class{k:02d}_{nm}.mrc"), v, APIX)
        write_mrc(j.out(f"class{k:02d}_mask.mrc"), (r < 0.8).astype(np.float32), APIX)
    summ = dict(particles=40, classes=2, sym="C1", apix=APIX, box=BOX, class_table=TABLE)
    if record:
        summ["helical"] = HR_RECORD
    prj.set_status(j, "finished", summ)
    return prj.job(j.id)


# --------------------------------------------------------------------------------------------- helparams itself
def test_one_value_stands_for_every_class_and_a_list_gives_one_per_class():
    assert hp.rise_given(dict(helical_rise_a=4.75)) and hp.rise_given(dict(helical_rise_a=[4.75, 4.82]))
    assert hp.rise_given(dict(helical_rise_a=("", 4.82)))
    assert not hp.rise_given(dict(helical_rise_a=[0.0, 0.0])) and not hp.rise_given(dict(helical_rise_a=()))
    assert not hp.rise_given(dict(helical_rise_a=0)) and not hp.rise_given({}) and not hp.rise_given(None)
    assert hp.class_value(dict(helical_rise_a=4.75), "helical_rise_a", 2) == 4.75
    assert hp.class_value(dict(helical_rise_a=[4.75]), "helical_rise_a", 2) == 4.75        # one value: every class
    assert hp.class_value(HR_PARAMS, "helical_twist_deg", 2) == -0.9
    assert hp.class_value(HR_PARAMS, "helical_sym", 1) == "C1"
    assert hp.class_rise(HR_PARAMS, 1) == 4.75 and hp.class_rise({}, 1) == 0.0
    assert hp.class_value(dict(helical_rise_a=[4.75, 4.75]), "helical_rise_a") == 4.75     # the same for all
    assert hp.class_value({}, "helical_twist_deg", 1) is None
    with pytest.raises(ValueError, match="choose the class"):                              # no class, two values
        hp.class_value(HR_PARAMS, "helical_rise_a")
    with pytest.raises(ValueError, match="class 3"):
        hp.class_value(HR_PARAMS, "helical_rise_a", 3)


def test_summary_record_of_one_class():
    one = dict(outer_diameter_a=80.0, z_percentage=0.3, rise_a=4.7)          # a Refine3D's: the record itself
    assert hp.summary_record(dict(helical=one), 0) is one and hp.summary_record(dict(helical=one), 2) is one
    rec = hp.summary_record(dict(helical=HR_RECORD), 2)
    assert rec["rise_a"] == 4.819 and rec["outer_diameter_a"] == 40.0 and rec["z_percentage"] == 0.3
    assert "classes" not in rec
    assert hp.summary_record(dict(helical=HR_RECORD), 3) == {} and hp.summary_record({}, 1) == {}
    with pytest.raises(ValueError, match="choose the class"):
        hp.summary_record(dict(helical=HR_RECORD), 0)
    assert hp.summary_record(dict(helical=dict(z_percentage=0.3, classes=[dict(rise_a=5.0)])), 0)["rise_a"] == 5.0


# --------------------------------------------------------------------------------------------- the consumers
def test_sharpen_reads_a_rise_per_class_as_helical():
    """The job's own sharpening of HeteroRefine's helical classes read the list as one number and failed, so their
    maps were never sharpened."""
    from celeris import sharpen as sh
    assert sh._is_helical(SimpleNamespace(params={"helical_rise_a": [5.253, 5.264]}))
    assert sh._is_helical(SimpleNamespace(params={"helical_rise_a": 4.75}))
    assert not sh._is_helical(SimpleNamespace(params={"helical_rise_a": [0.0, 0.0]}))
    assert not sh._is_helical(SimpleNamespace(params={"helical_rise_a": 0}))
    assert not sh._is_helical(SimpleNamespace(params={}))


def test_density_modify_takes_a_helical_hetero_class_s_own_mask(tmp_path):
    """DensityModify on a class of a helical HeteroRefine, mask auto: the class's own mask (as for a helical
    Refine3D), not an automatic one over the whole box length."""
    from celeris.denmod import DensityModifySettings, _mask_for
    p = str(tmp_path / "class02_mask.mrc")
    m = np.zeros((BOX,) * 3, np.float32)
    m[4:20, 4:20, :] = 1.0
    write_mrc(p, m, APIX)
    src = SimpleNamespace(type="HeteroRefine", params=dict(HR_PARAMS), name="012_HeteroRefine_het",
                          find=lambda n: p if n == "class02_mask.mrc" else None)
    h = np.zeros((BOX,) * 3, np.float32)
    got, where, _ = _mask_for(SimpleNamespace(rel=lambda x: x), src, DensityModifySettings(cls=2), h, h, APIX,
                              log=lambda *a: None, cls=2)
    assert where == p and np.array_equal(got, m)


def test_fit_model_takes_the_chosen_class_s_screw(tmp_path):
    """FitModel / RefineModel (symmetry map) on a helical HeteroRefine class: that class's refined rise and twist
    (summary record), else its given ones; before, the list failed in float()."""
    from celeris.modelfit import FitModelSettings, _target
    prj = Project(str(tmp_path / "prj"))
    het = _hetero(prj)
    tg = _target(prj, SimpleNamespace(params={"map": f"{het.id}:2"}), FitModelSettings())
    assert tg["helical"] == (4.819, -0.91)
    tg = _target(prj, SimpleNamespace(params={"map": het.id}), FitModelSettings(cls=1))
    assert tg["helical"] == (4.751, -1.21)
    tg = _target(prj, SimpleNamespace(params={"map": het.id}), FitModelSettings())      # the largest class: 2
    assert tg["helical"] == (4.819, -0.91)
    bare = _hetero(prj, record=False, label="bare")                                      # no record: the settings
    assert _target(prj, SimpleNamespace(params={"map": f"{bare.id}:1"}), FitModelSettings())["helical"] == (4.75, -1.2)


def test_deposition_reads_a_helical_hetero_class(tmp_path):
    """A deposition of a helical HeteroRefine class: reconstruction method HELICAL (a list read as no rise gave
    SINGLE PARTICLE) and the helical entity of the map's class."""
    from celeris import deposition as dp
    prj = Project(str(tmp_path / "prj"))
    het = _hetero(prj)
    ss = prj.summary_of(het)
    assert dp._method(prj, het, het) == ("HELICAL", "FILAMENT")
    assert dp._helix_of(het, het, ss) == (4.819, -0.91, "C2")                   # its own map: the largest class
    sharp = SimpleNamespace(id=het.id + 1, type="Sharpen", params={"refine": het.id, "cls": 1})
    assert dp._helix_of(sharp, het, ss) == (4.751, -1.21, "C1")
    bare = _hetero(prj, record=False, label="bare")
    assert dp._helix_of(SimpleNamespace(id=bare.id + 5, type="Sharpen", params={"cls": 2}), bare,
                        prj.summary_of(bare)) == (4.82, -0.9, "C2")


def test_volume_tools_helical_mask_of_a_hetero_class(tmp_path):
    """VolumeTools align of a helical HeteroRefine class: that class's helical FSC mask (its own diameter); the
    per-class record read as one had none."""
    from celeris.voltools import helical_fsc_mask
    prj = Project(str(tmp_path / "prj"))
    het = _hetero(prj)
    vol = np.zeros((BOX,) * 3, np.float32)
    m2 = helical_fsc_mask(prj, f"{het.id}:2", vol, APIX)
    m1 = helical_fsc_mask(prj, het.id, vol, APIX, cls=1)
    assert m1 is not None and m2 is not None
    s1, s2 = float(m1.sum()), float(m2.sum())
    assert s2 > s1                                                # 40 A against 30 A across
    same = lambda m, want: m is not None and float(m.sum()) == pytest.approx(want)       # noqa: E731
    assert same(helical_fsc_mask(prj, het.id, vol, APIX), s2)    # no class named: the largest class (2)
    sharp = prj.new_job("Sharpen", dict(refine=het.id, cls=1), [het], "sh")
    assert same(helical_fsc_mask(prj, sharp.id, vol, APIX), s1)  # a Sharpen of class 1: its refinement's class 1
    dm = prj.new_job("DensityModify", dict(maps=het.id, cls=1), [het], "dm")
    assert same(helical_fsc_mask(prj, dm.id, vol, APIX), s1)     # a DensityModify (its input is `maps`)
    vt = prj.new_job("VolumeTools", dict(operation="lowpass", map=het.id, cls=0, maps=[]), [het], "vt")
    assert same(helical_fsc_mask(prj, vt.id, vol, APIX), s2)     # made with class 0: the largest class's


def test_view_frame_of_a_helical_hetero_map_spans_the_box(tmp_path):
    """The viewer's frame of a helical HeteroRefine's maps: the filament runs through the box (a list read as no
    rise gave a particle frame)."""
    from celeris.viewframe import _derive
    prj = Project(str(tmp_path / "prj"))
    het = _hetero(prj)
    got = _derive(prj, het)
    assert got is not None and got["side_a"] == float("inf")


def test_live_refine_stage_given_a_hetero_refine(tmp_path):
    """The Live refine stage takes a HeteroRefine (livesession.state TYPES): its tick read the rise list as one number
    and failed; the helical-symmetry hint read it so too (the error caught: no hint for a HeteroRefine without
    helical classes)."""
    from celeris.livesession.counts import _helical_hint
    from celeris.livesession.refine import _helical_lattice
    assert not _helical_lattice(dict(HR_PARAMS))                  # (HeteroRefine has no helical_start)
    assert _helical_lattice(dict(helical_rise_a=[4.75, 4.82], helical_start="lattice"))
    assert not _helical_lattice(dict(helical_rise_a=[0.0, 0.0], helical_start="lattice"))
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(box=BOX, out_apix=APIX), [], "ex")
    prj.table(ex, "particles").write(dict(uid=np.arange(8, dtype=np.int64), psi_prior_deg=np.zeros(8, np.float32)),
                                     np.ones(8, np.uint32))
    prj.set_status(ex, "finished", dict(particles=8, box=BOX))
    flat = prj.new_job("HeteroRefine", dict(helical_rise_a=[0.0, 0.0], references=["1", "2"]), [ex], "flat")
    prj.set_status(flat, "finished", dict(particles=8, classes=2, class_table=TABLE, resolution_a=8.0))
    d = dict(stages=dict(extract=dict(job=ex.id), class2d=dict(job=None)))
    got = _helical_hint(prj, d, dict(best=flat.id, options={}), None, prj.jobs())
    assert got is not None and got.get("map") == flat.id         # not helical: find the symmetry on its map
    het = _hetero(prj)
    assert _helical_hint(prj, d, dict(best=het.id, options={}), None, prj.jobs()) is None    # helical already


def test_refine_one_class_of_a_helical_hetero_refine_keeps_its_screw(P):
    """Next after a helical HeteroRefine, "refine class k on its own": the Refine3D carries class k's screw (refined
    rise and twist from the summary record, else the given ones; its point group and diameter) - it was made with no
    helical settings at all, so a helical class was refined without its screw. A HeteroRefine without helical classes
    suggests the plain one."""
    from celeris import jobinputs as ji
    from celeris.jobs import check_job
    prj, het = P["prj"], P["het"]
    summ = prj.summary_of(het)                       # class 2 the best (not the first class): it is the one refined
    for c, r in zip(summ["class_table"], (6.0, 3.5, 9.0)):
        c["resolution_a"] = r
    prj.write_summary(het, summ)

    def refine_one():
        nx = [x for x in ji.suggest_next(prj, het.id) if x["type"] == "Refine3D"
              and str(x["inputs"].get("particles", "")).startswith(f"{het.id}:")]
        assert len(nx) == 1, nx
        return int(str(nx[0]["inputs"]["particles"]).split(":")[1]), nx[0]

    k, plain = refine_one()
    assert k == 2 and "helix" not in plain["inputs"]
    assert not any(str(key).startswith("helical_") for key in plain["settings"])
    prj.set_params(het, helical_rise_a=[4.75, 4.82, 4.9], helical_twist_deg=[-1.2, -0.9, -0.8],
                   helical_sym=["C1", "C2", "C1"], helical_outer_a=[30.0, 40.0, 50.0])
    het = prj.job(het.id)
    k2, given = refine_one()
    assert k2 == k
    st = given["settings"]
    assert (st["helical_rise_a"], st["helical_twist_deg"], st["helical_sym"], st["helical_outer_a"]) == \
        ([4.75, 4.82, 4.9][k - 1], [-1.2, -0.9, -0.8][k - 1], ["C1", "C2", "C1"][k - 1], [30.0, 40.0, 50.0][k - 1])
    assert "helical" in given["why"] and "C2" in given["why"]
    assert given["inputs"]["helix"] == 0          # (no helix job preselected over the given screw)
    ok = check_job(prj, "Refine3D", given["inputs"], given["settings"])  # the job as suggested is not refused
    assert ok["ok"], ok["error"]
    assert ok["settings"]["helical_rise_a"] == 4.82 and ok["settings"]["helical_sym"] == "C2"
    summ = prj.summary_of(het)
    summ["helical"] = dict(z_percentage=0.3, classes=[
        dict(sym=["C1", "C2", "C1"][i], outer_diameter_a=[31.0, 41.0, 51.0][i], rise_a=[4.751, 4.819, 4.902][i],
             twist_deg=[-1.21, -0.91, -0.81][i]) for i in range(3)])
    prj.write_summary(het, summ)
    _, refined = refine_one()
    st = refined["settings"]
    assert (st["helical_rise_a"], st["helical_twist_deg"], st["helical_sym"], st["helical_outer_a"]) == \
        (4.819, -0.91, "C2", 41.0)
    assert "sym" not in refined.get("auto_keys", [])           # (a helical job: sym is not filled from the inputs)


def test_every_refine3d_on_a_helical_class_takes_its_screw(P):
    """Any Refine3D made on one class of a helical HeteroRefine (the form, Refine each class - jobeach -, the API) with
    no rise given takes that class's screw at make time (jobinputs_apply._class_screw), however the class is given -
    before, only Next's suggestion could carry it and every other route refined the class without it. A helix job with
    another screw is refused; a rise given is the user's and stays; a class out of range is refused as before."""
    import dataclasses
    from celeris import jobeach, jobs
    from celeris.jobinputs import class_helix
    prj, het = P["prj"], P["het"]
    flat = jobs.check_job(prj, "Refine3D", {"particles": f"{het.id}:2"}, {})
    assert flat["ok"], flat["error"]
    assert flat["settings"]["helical_rise_a"] == 0.0           # (a HeteroRefine without helical classes: none)
    prj.set_params(het, helical_rise_a=[4.75, 4.82, 4.9], helical_twist_deg=[-1.2, -0.9, -0.8],
                   helical_sym=["C1", "C2", "C1"], helical_outer_a=[30.0, 40.0, 50.0])
    form = dataclasses.asdict(jobs.Refine3DSettings())       # the form sends every setting, at its default
    sel = P["sel"]
    for k, want in ((1, (4.75, -1.2, "C1", 30.0)), (2, (4.82, -0.9, "C2", 40.0))):
        # the class given as particles "job:class", as poses "job:class", or as the job with one class listed
        for ins, st in (({"particles": f"{het.id}:{k}"}, {}), ({"particles": f"{het.id}:{k}"}, dict(form)),
                        ({"particles": sel.id, "poses": f"{het.id}:{k}"}, {}),
                        ({"particles": het.id}, dict(classes=[k])),
                        ({"particles": sel.id, "poses": het.id}, dict(form, classes=[k]))):
            c = jobs.check_job(prj, "Refine3D", ins, st)
            assert c["ok"], (ins, c["error"])
            got = c["settings"]
            assert (got["helical_rise_a"], got["helical_twist_deg"], got["helical_sym"], got["helical_outer_a"]) \
                == want, ins
    both = jobs.check_job(prj, "Refine3D", {"particles": het.id}, dict(classes=[1, 2]))
    assert not both["ok"] or both["settings"]["helical_rise_a"] == 0.0     # (two classes: no one class's screw;
    #   two HeteroRefine classes are separate frames, refused)
    # a helix job (the form preselects the newest): the same screw is taken; another one is refused, not taken
    same, other = (prj.new_job("HelicalIndex", {}, [], n) for n in ("same", "other"))
    prj.set_status(same, "finished", dict(chosen=dict(rise_a=4.82, twist_deg=-0.9, sym="C2", source="typed")))
    prj.set_status(other, "finished", dict(chosen=dict(rise_a=4.82, twist_deg=-0.9, sym="C1", source="typed")))
    flip = prj.new_job("HelicalIndex", {}, [], "flip")              # the same screw, the other hand
    prj.set_status(flip, "finished", dict(chosen=dict(rise_a=4.82, twist_deg=0.9, sym="C2", source="typed")))
    for h in (same, flip):                         # the class's hand and diameter stay (the helix holds neither)
        ok = jobs.check_job(prj, "Refine3D", {"particles": f"{het.id}:2", "helix": h.id}, {})
        assert ok["ok"], ok["error"]
        got = ok["settings"]
        assert (got["helical_rise_a"], got["helical_twist_deg"], got["helical_sym"], got["helical_outer_a"]) == \
            (4.82, -0.9, "C2", 40.0)
    dup = jobs.check_job(prj, "Refine3D", {"particles": het.id}, dict(classes=[2, 2]))
    assert dup["ok"] and dup["settings"]["helical_rise_a"] == 4.82, dup["error"]
    one = jobs.check_job(prj, "Refine3D", {"particles": P["sel3"].id}, {})     # a Select of class 1's particles
    assert one["ok"], one["error"]
    assert (one["settings"]["helical_rise_a"], one["settings"]["helical_twist_deg"]) == (4.75, -1.2)
    no = jobs.check_job(prj, "Refine3D", {"particles": f"{het.id}:2", "helix": other.id},
                        dict(helical_rise_a=4.82, helical_twist_deg=-0.9))      # (the form filled from that job)
    assert not no["ok"] and "Clear the helix input" in no["error"], no
    plan = jobeach.plan(prj, "Refine3D", {"particles": [f"{het.id}:1", f"{het.id}:3"]})
    assert [x["ok"] for x in plan] == [True, True], [x["error"] for x in plan]
    made = [jobs.check_job(prj, "Refine3D", x["inputs"], x["settings"])["settings"] for x in plan]
    assert [(m["helical_rise_a"], m["helical_twist_deg"]) for m in made] == [(4.75, -1.2), (4.9, -0.8)]
    mine = jobs.check_job(prj, "Refine3D", {"particles": f"{het.id}:2"}, dict(helical_rise_a=4.7, helical_twist_deg=-1.0))
    assert mine["ok"], mine["error"]
    assert (mine["settings"]["helical_rise_a"], mine["settings"]["helical_twist_deg"], mine["settings"]["helical_sym"]) \
        == (4.7, -1.0, "C1")
    assert class_helix(prj, "Refine3D", f"{het.id}:9") == {}
    bad = jobs.check_job(prj, "Refine3D", {"particles": f"{het.id}:9"}, {})
    assert not bad["ok"] and "class" in bad["error"]
    assert class_helix(prj, "LocalRefine", f"{het.id}:2") == {} and class_helix(prj, "Refine3D", P["r3"].id) == {}


def test_inline_run_with_an_empty_optional_input_waits_for_no_job_zero(P, monkeypatch):
    """api run(inline=True) of Next's helical-class Refine3D (helix 0: no helix job): the inline wait for the inputs
    skips 0 - it looked up job 0 and failed."""
    import celeris as cel
    from celeris import jobs

    class Made(Exception):
        pass

    def fake_new_job(*a, **k):
        raise Made()
    monkeypatch.setattr(jobs, "new_job", fake_new_job)
    het = P["het"]
    with pytest.raises(Made):
        cel.open(P["prj"].root).run("Refine3D", {"particles": f"{het.id}:2", "helix": 0}, {}, inline=True, log=False)
