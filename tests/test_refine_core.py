# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One refinement core (celeris/refinecore.py): the jobs that inherit RefineCore pass every
core setting they support on to the engine, and refuse the ones they declare unsupported. CPU, no project."""
import dataclasses

import numpy as np

import pytest

from celeris import refinecore as rc
from celeris.jobs import HeteroRefineSettings, Refine3DSettings
from celeris.jobspec import coerce, schema
from celeris.subtract import LocalRefineSettings

JOBS = (Refine3DSettings, LocalRefineSettings, HeteroRefineSettings)
# another value of each engine-translated core field (one the settings accept)
OTHER = dict(sym="C2", n_iter=3, min_step_deg=0.9, n_local=2, drop_frac=0.25, limit_tilt_deg=30.0, limit_tilt_min_deg=20.0,
             limit_tilt_max_deg=160.0, mask_tighten="edges", grid_correct=True, local_reg=None, local_reg_window=2.0,
             local_reg_power=0.5, local_reg_kappa=1.0, local_reg_noise="solvent", local_reg_rho_max=5.0,
             local_reg_stats="modified", local_reg_gain="hard", local_reg_mask_floor=0.5, align_res_factor=1.5,
             ref_denmod=True, ref_denmod_from_a=5.0, ref_denmod_strength=0.5, marginalize=3, insertion="top4",
             noise_model="shell", noise_start=True, particle_scale=None, particle_weights=None, particle_weights_from_a=12.0, wiener=1.0, pad=1,
             pose_fine=2, pose_window=2.0, soft_mass=0.5, soft_max=64, pose_temperature=2.0, soft_final=2, subpixel=None,
             save_iterations=True, prior_deg=2.0, prior_a=2.0, relax_sym="D2")


def _plain(v):
    """What a hook was made with: its attributes and the simple values its closure holds."""
    out = sorted((k, repr(x)) for k, x in (getattr(v, "__dict__", None) or {}).items())
    for c in getattr(v, "__closure__", None) or ():
        x = c.cell_contents
        if isinstance(x, (int, float, str, bool)):
            out.append(repr(x))
    return out or repr(v)


def _args(s):
    a = rc.engine_args(s, log=lambda *x: None)
    hook = a.get("ref_prior")           # the density-modification hook: compared by what it was made with
    if hook is not None:
        a["ref_prior"] = _plain(hook)
    return {k: repr(v) for k, v in a.items()}


def test_engine_arguments_compare_by_value_not_by_address():
    """_args compares repr()s: an argument whose repr is its memory address made equal settings look different and,
    when the allocator gave a freed object's address again, different settings look equal (limit_tilt_min_deg /
    limit_tilt_max_deg reported as passing nothing on, on some interpreters only)."""
    s = dataclasses.replace(Refine3DSettings(), limit_tilt_deg=30.0)
    assert _args(s) == _args(dataclasses.replace(s))
    assert not any(" object at 0x" in v for v in _args(s).values()), _args(s)
    assert _args(s)["limit_tilt"] != _args(dataclasses.replace(s, limit_tilt_min_deg=20.0))["limit_tilt"]


def test_core_is_inherited_and_declared():
    core = set(rc.CORE_FIELDS)
    assert set(rc.engine_fields()) | set(rc.DRIVER_FIELDS) == core      # every core field has one reader
    for cls in JOBS:
        assert issubclass(cls, rc.RefineCore)
        assert set(rc.unsupported(cls)) <= core
    assert set(rc.unsupported(Refine3DSettings)) == {"relax_sym"}  # (Refine3D relaxes its sym: sym_relax)


@pytest.mark.parametrize("cls", JOBS, ids=lambda c: c.__name__)
def test_every_supported_core_setting_reaches_the_engine(cls):
    """A core setting a job accepts and then ignores is the drift this guards against."""
    un = rc.unsupported(cls)
    base = cls()
    ref = _args(base)
    silent = []
    for f in rc.engine_fields():
        if f in un or f in ("noise_groups", "regulariser"):     # (noise per micrograph needs a particle source: its
            continue                                              # own test; regulariser has one value left, "fixed")
        v = OTHER[f]
        if v is None:
            v = not getattr(base, f)
        if f == "limit_tilt_min_deg" or f == "limit_tilt_max_deg":       # (an edge other than limit_tilt_deg's own:
            s = dataclasses.replace(base, limit_tilt_deg=30.0, **{f: v})  # 30 gives 30 and 150)
            if _args(s) == _args(dataclasses.replace(base, limit_tilt_deg=30.0)):
                silent.append(f)
            continue
        if f == "insertion":
            s = dataclasses.replace(base, insertion=v)
        elif f in ("ref_denmod_from_a", "ref_denmod_strength"):
            s = dataclasses.replace(base, ref_denmod=True, **{f: v})
            if _args(s) == _args(dataclasses.replace(base, ref_denmod=True)):
                silent.append(f)
            continue
        else:
            s = dataclasses.replace(base, **{f: v})
        if _args(s) == ref:
            silent.append(f)
    assert not silent, f"{cls.__name__} accepts {silent} and passes nothing on: wire them or declare them UNSUPPORTED"


@pytest.mark.parametrize("cls", JOBS, ids=lambda c: c.__name__)
def test_unsupported_settings_are_hidden_and_refused(cls):
    un = rc.unsupported(cls)
    sch = {f["name"]: f for f in schema(cls)}
    args = rc.engine_args(cls(), log=lambda *x: None)
    for f, why in un.items():
        assert sch[f]["unsupported"] == why
        if f in rc.engine_fields():
            assert rc.engine_fields()[f] not in args or any(
                g not in un for a, fs, _ in rc._rows() if a == rc.engine_fields()[f] for g in fs[:1])
        d = sch[f]["default"]
        assert coerce(cls, {f: d}) == {f: tuple(d) if isinstance(d, list) else d}       # its default passes
        v = OTHER.get(f)
        if v is None:
            v = (not d) if isinstance(d, bool) else None
        if v is not None and v != d:
            with pytest.raises(ValueError, match="cannot use this setting"):
                coerce(cls, {f: v})
    for f in sch:
        if f not in un:
            assert "unsupported" not in sch[f]


def test_unsupported_settings_are_not_on_the_form():
    from celeris import jobs, uimeta
    from celeris.jobspec import describe
    reg = jobs.registry()
    for t, cls in (("LocalRefine", LocalRefineSettings), ("HeteroRefine", HeteroRefineSettings)):
        d = uimeta.annotate([describe(reg[t])])[0]
        shown = {f["name"] for f in d["settings"]}
        assert not shown & set(rc.unsupported(cls))
        assert {f.name for f in dataclasses.fields(cls)} - set(rc.unsupported(cls)) == shown


def test_several_models_call_drops_the_one_model_arguments():
    from celeris.abinitio import ONE_MODEL_ONLY
    s = dataclasses.replace(HeteroRefineSettings(), references=("1", "2"))
    one, many = rc.engine_args(s, log=lambda *x: None), rc.engine_args(s, several=True, log=lambda *x: None)
    assert set(one) - set(many) == set(ONE_MODEL_ONLY) & set(one) and set(many) <= set(one)
    assert set(ONE_MODEL_ONLY) <= set(one)                  # each is an argument the core makes
    assert set(rc.several_models_unsupported()) <= set(rc.CORE_FIELDS)


def test_hetero_one_model_settings_need_the_per_class_stage():
    """A setting the engine runs with one model only would do nothing in a classification alone: refused when the job
    is made, taken with class_refine_iters (the per-class refinement that runs it)."""
    from celeris import jobs
    for k, v in (("ref_denmod", True), ("local_reg", True), ("insertion", "final"), ("noise_groups", "micrograph"),
                 ("marginalize", 4)):
        s = dataclasses.replace(HeteroRefineSettings(), references=("1", "2"), **{k: v})
        with pytest.raises(ValueError, match="class_refine_iters"):
            jobs.hetero_refine_job(None, 1, 2, s)
    s = dataclasses.replace(HeteroRefineSettings(), references=("1", "2"), class_refine_iters=4, soft=True)
    with pytest.raises(ValueError, match="not with soft classes"):
        jobs.hetero_refine_job(None, 1, 2, s)


def test_multibody_declares_what_its_own_search_lacks():
    """MultiBody has its own joint search (no engine_args): every core setting is either declared unsupported or read
    by its run (multibody.py names it)."""
    import inspect

    from celeris import multibody
    assert issubclass(multibody.MultiBodySettings, rc.RefineCore)
    un = rc.unsupported(multibody.MultiBodySettings)
    src = inspect.getsource(multibody)
    lost = [f for f in rc.CORE_FIELDS if f not in un and f"s.{f}" not in src and f not in (
        "local_reg_window", "local_reg_power", "local_reg_kappa", "local_reg_noise", "local_reg_rho_max",
        "local_reg_gain", "ref_denmod", "ref_denmod_from_a", "ref_denmod_strength", "gpus", "scratch", "max_res_a",
        "diameter_a")]
    # (the listed ones go through jobs.local_reg_opts / _ref_denmod_prior and the common loading stage)
    assert not lost, lost
    assert "local_reg_opts(s)" in src and "_ref_denmod_prior(s" in src and "load(project, job, s" in src
    load_src = inspect.getsource(rc.load)
    assert all(f"s.{f}" in load_src for f in ("max_res_a", "diameter_a", "gpus"))


def test_continued_refinement_starts_near_the_step_its_poses_ended_at(monkeypatch):
    """Poses from a refinement that ended at a fine step: the next refinement's first step is CONTINUE_STEP x that
    (jobs.continued_step -> refine_particles(step_cap=)); other poses jobs, or a refinement without a history: the
    engine's own."""
    from types import SimpleNamespace as NS

    from celeris import jobs as J

    class P:
        def __init__(self, hist):
            self.hist = hist

        def summary_of(self, j):
            return dict(history=self.hist)

    hist = [dict(it=1, step=1.6), dict(it=2, step=0.5)]
    monkeypatch.delenv("CELERIS_CONTINUE_STEP", raising=False)
    assert J.CONTINUE_STEP == 0 and J.continued_step(P(hist), NS(type="Refine3D")) is None      # off by default
    monkeypatch.setenv("CELERIS_CONTINUE_STEP", "2")
    assert J.continued_step(P(hist), NS(type="Refine3D")) == 1.0
    assert J.continued_step(P(hist), NS(type="ImportParticles")) is None
    assert J.continued_step(P([]), NS(type="Refine3D")) is None
    assert J.continued_step(P(hist), None) is None
    monkeypatch.setenv("CELERIS_CONTINUE_STEP", "0")
    assert J.continued_step(P(hist), NS(type="Refine3D")) is None
    import inspect

    from celeris import abinitio as ab
    src = inspect.getsource(ab.refine_particles)
    assert "step_cap" in src and "step = max(step_min, step_cap)" in src


def test_one_results_stage_for_every_refinement_job():
    """The engine's side results are copied once (refinecore.engine_out) and the pose table and the shared summary
    keys come from one place: no refinement job reads refine_particles.last_score / last_weights / last_memory_fallback
    for its own table or summary."""
    import inspect

    import numpy as np

    from celeris import jobs as J
    from celeris import refinecore as rc
    from celeris import subtract as S
    for fn in (J._refine3d_round, S.run_local_refine, J.run_hetero_refine):
        src = inspect.getsource(fn)
        assert "rc.engine_out()" in src and "rc.close_summary(summ, eo, apix)" in src, fn.__name__
    for fn in (J._refine3d_round, S.run_local_refine):
        src = inspect.getsource(fn)
        assert "rc.pose_columns(" in src and "rc.base_summary(" in src and "last_score" not in src, fn.__name__
    o = rc.EngineOut()
    o.used = np.array([True, False, True])
    o.search_limits, o.soft_final, o.fsc_guard = dict(snapped=3), dict(iterations=2), [4]
    o.memory_fallback = [dict(iteration=2, allowed="10 GiB", step="pad 1", where="estep")]
    s = type("S", (), dict(sym="C2"))()
    summ = rc.base_summary(s, o, 3, 3, 1, 12.34)
    assert summ == dict(particles=3, images=3, particles_used=2, duplicates_removed=1, duplicate_distance_a=12.3, sym="C2")
    summ["resolution_a"] = 2.0
    rc.close_summary(summ, o, 1.0)
    assert summ["search_limits"] == dict(snapped=3) and summ["soft_final"] == dict(iterations=2)
    assert summ["fsc_guard_iterations"] == [4] and summ["memory_fallback"][0]["step"] == "pad 1"
    assert summ.get("resolution_at_nyquist") and len(summ["warnings"]) == 2


def test_one_start_and_file_stage_for_every_refinement_job(monkeypatch):
    """The start's decisions - which reference and class, the starting resolution, the scale to the images with its
    sign warning, the half-map start - and a model's files come from refinecore: no refinement job scales its start
    or picks its reference class with code of its own."""
    import inspect

    import numpy as np
    import torch

    from celeris import jobs as J
    from celeris import refinecore as rc
    from celeris import subtract as S
    for fn in (J._refine3d_round, S.run_local_refine):
        src = inspect.getsource(fn)
        assert "rc.reference(" in src and "rc.start_res(" in src and "rc.scale_start(" in src, fn.__name__
        assert "rc.half_start(" in src and "_scale_to_data(" not in src and "reference_class" not in src, fn.__name__
    for fn in (J._refine3d_round, J.run_hetero_refine):
        src = inspect.getsource(fn)
        assert "rc.model_files(" in src and "write_model_maps(" not in src and "report_mask(" not in src, fn.__name__
    s = type("S", (), dict(res_start_a=0.0, reference_map="", reference_class=0, classes=()))()
    r = rc.Reference()
    r.res_a = 4.2
    assert rc.start_res(s, r) == 8.0                    # never finer than 8 A
    r.res_a = 11.0
    assert rc.start_res(s, r) == 11.0
    s.res_start_a = 6.0
    assert rc.start_res(s, r) == 6.0                    # the user's value wins
    assert rc.reference(None, None, s).map is None and rc.reference(None, None, s, posed=False).res_a == 30.0
    # the scale: applied to the map and its halves, a negative one kept and warned about (not for a featureless start)
    from celeris import jobs_report, jobs_refine3d, jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_report, jobs_refine3d, jobs_hetero):
        monkeypatch.setattr(_mod, "_scale_to_data", lambda *a, **k: -2.0)
    vol, hs = torch.ones(4, 4, 4), [torch.ones(4, 4, 4), 2 * torch.ones(4, 4, 4)]
    warn, lines = [], []
    idx, A0, t0 = torch.arange(2), torch.zeros(2, 3, 3), torch.zeros(2, 2)
    # (two half maps: each scaled by its own half set's fit - refinecore.half_scales - and refused without half sets)
    v, h, sc = rc.scale_start(None, idx, A0, t0, vol, 4, 8.0, log=lines.append, warnings=warn, halves=hs,
                              half=np.array([0, 1]))
    assert sc == -2.0 and float(v[0, 0, 0]) == -2.0 and float(h[0][0, 0, 0]) == -2.0 and float(h[1][0, 0, 0]) == -4.0
    assert float(vol[0, 0, 0]) == 1.0
    assert len(warn) == 3 and all("-2" in w_ for w_ in warn) and lines            # (the map, half 1, half 2)
    with pytest.raises(ValueError, match="half set"):
        rc.scale_start(None, idx, A0, t0, vol, 4, 8.0, halves=hs)
    warn = []
    v, h, _ = rc.scale_start(None, None, None, None, vol, 4, 8.0, warnings=warn, sign=False)
    assert h is None and not warn and np.isclose(float(v.mean()), -2.0)
    # the files: the refinement's own mask when it has one, zeros for a class without particles
    wrote = []
    monkeypatch.setattr(J, "write_model_maps", lambda job, m, mask, h1, h2, apix, pre="": wrote.append((pre, mask)))
    monkeypatch.setattr(J, "report_mask", lambda *a, **k: "made")
    own = torch.ones(4, 4, 4)
    clf = type("C", (), dict(p=type("P", (), dict(diameter_a=100.0))(), envelope_a=None))()
    assert rc.model_files(None, clf, vol, vol, vol, 1.0, 4.0, mask=own) is own
    assert float(rc.model_files(None, clf, vol, vol, vol, 1.0, 4.0, mask=own, pre="class02_", empty=True).sum()) == 0
    assert rc.model_files(None, clf, vol, vol, vol, 1.0, 4.0) == "made"
    assert [w[0] for w in wrote] == ["", "class02_", ""]


def test_pose_prior_and_symmetry_copies_reach_the_engine():
    """prior_deg / prior_a -> refine_particles(prior=...), copy-aware with relax_sym (its operators); relax_sym ->
    relax_ops for every iteration; off by default (no prior, no copies) - and LocalRefine keeps its own priors."""
    a = rc.engine_args(Refine3DSettings(), log=lambda *x: None)
    assert a["prior"] is None and "relax_ops" not in a     # (Refine3D relaxes its own sym: jobs.relaxed_pass)
    a = rc.engine_args(HeteroRefineSettings(references=("1", "2")), several=True, log=lambda *x: None)
    assert "prior" not in a and a["relax_ops"] is None and a["relax_iters"] == 0     # (HeteroRefine: no pose priors)
    assert {"prior_deg", "prior_a"} <= set(rc.unsupported(HeteroRefineSettings))
    s = HeteroRefineSettings(references=("1", "2"), relax_sym="D2", n_iter=7)
    a = rc.engine_args(s, several=True, log=lambda *x: None)
    assert tuple(a["relax_ops"].shape) == (4, 3, 3) and a["relax_iters"] == 8
    a = rc.engine_args(dataclasses.replace(s, relax_sym="C1"), several=True, log=lambda *x: None)
    assert a["relax_ops"] is None
    assert {"prior_deg", "prior_a", "relax_sym"} <= set(rc.unsupported(LocalRefineSettings))
    assert "prior" not in rc.engine_args(LocalRefineSettings(), log=lambda *x: None)


def test_pose_prior_is_copy_aware():
    """abinitio.PosePrior with ops: a hypothesis at another symmetry copy of the centre costs nothing; without ops it
    costs its full angle."""
    import torch
    from celeris.abinitio import PosePrior, symmetry_ops
    clf = type("C", (), dict(p=type("P", (), dict(image_mask_a=0.0))(), radius_a=50.0, box_a=128.0))()
    S = symmetry_ops("D2").float()
    A0 = torch.eye(3)[None]
    Ac = (A0[0] @ S[1])[None, None, None]                       # (nb 1, M 1, J 1, 3, 3): copy 2 of the centre
    tt, sg = torch.zeros(1, 1, 2), torch.zeros(1, 2)
    plain = PosePrior(clf, A0, torch.zeros(1, 2), 64, sigma_deg=2.0)
    aware = PosePrior(clf, A0, torch.zeros(1, 2), 64, sigma_deg=2.0, ops=S)
    assert float(plain.log_prior(Ac, tt, sg, 0, 1, "cpu")) < -100
    assert abs(float(aware.log_prior(Ac, tt, sg, 0, 1, "cpu"))) < 1e-3


def test_localrefine_local_reg_noise_is_unsupported():
    """LocalRefine measures local_reg's noise outside the particle's sphere (subtract.run_local_refine), so fsc and
    solvent ran alike: the form leaves the setting out, a non-default value is refused, and a job made before (version
    5) loses the stored value on reading, which changes nothing it ran with."""
    from types import SimpleNamespace as NS

    from celeris.jobspec import settings_of
    assert "local_reg_noise" in rc.unsupported(LocalRefineSettings)
    row = {f["name"]: f for f in schema(LocalRefineSettings)}["local_reg_noise"]
    assert row.get("unsupported")
    with pytest.raises(ValueError, match="local_reg_noise"):
        coerce(LocalRefineSettings, dict(local_reg_noise="solvent"))
    old = NS(params=dict(local_reg=True, local_reg_noise="solvent", settings_version=5))
    s = settings_of(old, LocalRefineSettings)
    assert s.local_reg_noise == "fsc" and s.local_reg
    assert rc.engine_args(s, log=lambda *a: None)["local_reg_opts"]["noise"] == "fsc"
    assert "local_reg_noise" not in rc.unsupported(Refine3DSettings)


def test_mcp_refine3d_has_the_refine3d_defaults(monkeypatch):
    """The MCP refine3d shortcut makes the Refine3D a dashboard or new_job makes with the same settings: local_reg not
    given = the Refine3D default (on, as the job's default)."""
    from types import SimpleNamespace

    from celeris import jobs, mcp_server
    got = []
    monkeypatch.setattr(mcp_server, "_p", lambda: object())
    monkeypatch.setattr(mcp_server, "_background_job", lambda *a: None)
    monkeypatch.setattr(jobs, "refine3d_job", lambda prj, p, q, r, s, label: got.append(s)
                        or SimpleNamespace(name="003_refine3d"))
    mcp_server.refine3d("001_extract", "002_initialmodel")
    assert got[-1] == jobs.Refine3DSettings() and got[-1].local_reg is True
    mcp_server.refine3d("001_extract", "002_initialmodel", local_reg=False)
    assert got[-1].local_reg is False


def _search_ref(monkeypatch, typ, summary, params=None, posed=False):
    """rc.reference on a fake reference job of this type and summary (no poses: a search from its map)."""
    from celeris import jobs as J
    rj = type("RJ", (), dict(name=f"009_{typ.lower()}", type=typ, params=params or {}, status="finished",
                             find=lambda self, n: "x"))()
    prj = type("P", (), dict(summary_of=lambda self, j: summary))()
    from celeris import jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_hetero):
        monkeypatch.setattr(_mod, "_reference_map", lambda rj_, cls: (None, 1.0, None))
    return rc.reference(prj, rj, type("S", (), dict(reference_map="", reference_class=0, classes=(2,)))(),
                        posed=posed)


def test_search_from_a_reference_job_starts_finer_for_small_particles(monkeypatch):
    """A search from a map without poses starts at the particle diameter / search_res_elements (8 - 30 A) when the
    reference is a map reconstructed from particles whose job reports a resolution 1.5x finer; an imported or model
    map, a coarser job, the user's res_start_a, a fallback particle size and jobs before version 10 keep the 30 A
    start. (Hemoglobin, 64 kDa, 80 A mask: from an InitialModel job 9.86 -> 7.99 A against the model; beta-gal / CB1
    at 17.9 A unchanged; a model map low-passed to 20 A as a file was worse from any start finer than 30 A.)"""
    s = Refine3DSettings()
    assert s.search_res_elements == 10.0 and s.res_start_a == 0.0
    # the jobs whose maps come from particles: the start follows the particle size
    for typ, summ in (("InitialModel", {"resolution_a": 4.77}), ("Refine3D", {"resolution_a": 3.1}),
                      ("Reconstruct", {"resolution_a": 5.0}), ("Sharpen", {"resolution_a": 3.1}),
                      ("Class3D", {"class_table": [{"cls": 1, "resolution_a": 9.0}, {"cls": 2, "resolution_a": 4.5}]})):
        R = _search_ref(monkeypatch, typ, summ)
        assert R.res_a == 30.0 and R.job_res_a is not None, typ      # (res_a: the 30 A trust without poses)
        assert rc.search_start_res(s, R, 80.0) == 8.0, typ
        assert abs(rc.search_start_res(s, R, 179.0) - 17.9) < 1e-9, typ
    assert _search_ref(monkeypatch, "Class3D", {"class_table": [{"cls": 2, "resolution_a": 4.5}]}).job_res_a == 4.5
    # imported, model and VolumeTools maps report a resolution that is not what they hold: 30 A, as for a file
    for typ, summ in (("ImportMap", {"resolution_a": 3.2}), ("ModelMap", {"resolution_a": 8.0}),
                      ("VolumeTools", {"resolution_a": 3.1})):
        R = _search_ref(monkeypatch, typ, summ)
        assert R.job_res_a is None and rc.search_start_res(s, R, 80.0) is None, typ
    R = _search_ref(monkeypatch, "InitialModel", {"resolution_a": 4.77})
    assert rc.search_start_res(s, R, 60.0) == 8.0                    # never finer than 8 A
    assert rc.search_start_res(s, R, 400.0) is None                  # a large particle: 30 A as before
    assert rc.search_start_res(s, R, 80.0, size_known=False) is None  # the 0.8 x box fallback, not a size
    assert rc.search_start_res(dataclasses.replace(s, res_start_a=20.0), R, 80.0) is None
    assert rc.search_start_res(dataclasses.replace(s, search_res_elements=0.0), R, 80.0) is None
    assert rc.search_start_res(s, R, 0.0) is None
    R6 = _search_ref(monkeypatch, "InitialModel", {"resolution_a": 6.0})
    assert rc.search_start_res(s, R6, 80.0) is None                  # 6 A x 1.5 is coarser than the 8 A start
    assert rc.search_start_res(s, R6, 90.0) == 9.0
    assert _search_ref(monkeypatch, "InitialModel", {}).job_res_a is None     # none reported
    # jobs made before version 10 keep the 30 A search; a preset of an older version does not carry the 0
    assert Refine3DSettings.migrate({}, 9)["search_res_elements"] == 0.0
    assert "search_res_elements" not in Refine3DSettings.migrate({}, 10)


def test_search_start_knows_an_imported_box_fallback_from_a_size():
    """export.job_source marks the particle size known (src.mask_diameter_known) only when it is one: none, or an
    import without particle_a (0.6 x the box, jobs.size_from_box "box"), is not, so its search keeps 30 A (hemoglobin
    imported that way: a 161 A mask for a 65 A particle)."""
    from celeris.export import size_known
    ex = type("Ex", (), dict(params=dict(imported=True, particle_a_from="box", particle_a=128.7, box_a_used=214.5)))()
    assert not size_known(None, ex, 128.7)
    ex.params["particle_a_from"] = "given"
    assert size_known(None, ex, 128.7)
    assert not size_known(None, ex, 0.0)
    extracted = type("Ex", (), dict(params=dict(particle_a=65.0, box_a_used=214.5)))()
    assert size_known(None, extracted, 65.0)


def test_refine3d_defaults_soft_final_and_late_rescues():
    """Refine3D (only) defaults to one soft final iteration; late rescues from a map alone are opt-in
    (late_rescue_auto off); a job that sets them keeps its own values."""
    s = Refine3DSettings()
    assert s.insertion == "final" and tuple(s.late_rescue_iters) == () and not s.late_rescue_auto
    assert s.late_rescue_frac == 1.0
    log = lambda *x: None                                               # noqa: E731
    assert rc.engine_args(s, log=log)["soft_final"] == 1
    assert rc.engine_args(dataclasses.replace(s, insertion="best"), log=log)["soft_final"] == 0
    assert rc.engine_args(dataclasses.replace(s, soft_final=2), log=log)["soft_final"] == 2     # the detailed value wins
    assert LocalRefineSettings().insertion == "best" and HeteroRefineSettings().insertion == "best"
    old = coerce(Refine3DSettings, dict(insertion="best", late_rescue_auto=False))   # a stored job keeps what it ran
    assert old["insertion"] == "best" and old["late_rescue_auto"] is False


def test_late_rescues_from_a_map_only():
    """jobs.late_rescue_of: a start from a map alone gets MAP_START_LATE_RESCUE (within n_iter: a short run is not held
    open for an iteration it never reaches); refinements from poses (continuations, chains, Live rounds) none; set
    iterations as set; share 0 or late_rescue_auto off: none."""
    from celeris import jobs
    assert jobs.late_rescue_of(Refine3DSettings(), from_map=True) == ()          # opt-in
    s = dataclasses.replace(Refine3DSettings(), late_rescue_auto=True)
    assert jobs.late_rescue_of(s, from_map=True) == jobs.MAP_START_LATE_RESCUE == (5, 7)
    assert jobs.late_rescue_of(s, from_map=False) == ()
    assert jobs.late_rescue_of(dataclasses.replace(s, n_iter=6), from_map=True) == (5,)
    assert jobs.late_rescue_of(dataclasses.replace(s, n_iter=4), from_map=True) == ()
    assert jobs.late_rescue_of(dataclasses.replace(s, late_rescue_auto=False), from_map=True) == ()
    assert jobs.late_rescue_of(dataclasses.replace(s, late_rescue_frac=0.0), from_map=True) == ()
    assert jobs.late_rescue_of(dataclasses.replace(s, late_rescue_iters=(6,)), from_map=False) == (6,)


def test_refine3d_presets_keep_what_they_were_measured_with():
    """Every built-in Refine3D preset was measured before the soft final / late rescue defaults: each pins best-pose
    insertion (or its own choice) and no late rescues from a map."""
    from celeris import jobpresets as jp
    ps = [p for p in jp.BUILTIN if p["type"] == "Refine3D"]
    assert ps
    for p in ps:
        v = p["values"]
        assert v.get("late_rescue_auto") is False, p["name"]
        assert v.get("insertion") in ("best", "final"), p["name"]
        assert "insertion" in v, p["name"]


def test_sym_relax_soft_final_once():
    """sym_relax: the main pass leaves the soft final iteration to the relaxed pass, unless that pass will not run
    (helical, or no point group to relax)."""
    from celeris import jobs
    s = dataclasses.replace(Refine3DSettings(), sym="C4", sym_relax=True)
    assert jobs.relax_defers_soft(s, False, "C4")
    assert not jobs.relax_defers_soft(s, False, "C1") and not jobs.relax_defers_soft(s, True, "C4")
    assert not jobs.relax_defers_soft(Refine3DSettings(sym="C4"), False, "C4")


@pytest.mark.parametrize("cls, want", [
    (np.array([-1, 0, 1, 1], np.int16), 2),          # cls -1 = no class (StatePathway): not counted
    (np.array([0, 1, 1, 2], np.float32), 2),         # a float column (Subtract wrote cls as float32)
    (np.array([np.nan, 2, 2, 0], np.float32), 3),    # a shard without the column reads NaN
])
def test_reference_class_from_poses_counts_assigned_labels(monkeypatch, cls, want):
    """The reference class taken from the poses' classes (the largest): labels are cast to integers and the
    unassigned ones (-1, NaN) left out - np.bincount raised on both (ValueError / TypeError)."""
    import types

    from celeris import jobs as J
    monkeypatch.setattr(J, "_reference_map", lambda rj, c: (np.zeros((4, 4, 4), np.float32), 1.0, c))
    rj = types.SimpleNamespace(type="Class3D", params={}, status="finished", id=1, name="001_class3d")
    prj = types.SimpleNamespace(summary_of=lambda j: {})
    s = types.SimpleNamespace(reference_class=0, reference_map="", classes=(), res_start_a=0)
    r = rc.reference(prj, rj, s, poses={"cls": cls}, n=len(cls), log=lambda *a: None)
    assert r.cls == want


def test_reference_class_refuses_poses_without_any_class(monkeypatch, tmp_path):
    import types

    from celeris import jobs as J
    monkeypatch.setattr(J, "_reference_map", lambda rj, c: (np.zeros((4, 4, 4), np.float32), 1.0, c))
    rj = types.SimpleNamespace(type="Class3D", params={}, status="finished", id=1, name="001_class3d")
    prj = types.SimpleNamespace(summary_of=lambda j: {})
    s = types.SimpleNamespace(reference_class=0, reference_map="", classes=(), res_start_a=0)
    with pytest.raises(ValueError, match="reference_class"):
        rc.reference(prj, rj, s, poses={"cls": np.array([-1, -1], np.int16)}, n=2, log=lambda *a: None)
    # an external start map replaces the class map: no class needed, the map read (it was refused before the read)
    from celeris.maputil import write_mrc
    f = str(tmp_path / "ext.mrc")
    write_mrc(f, np.ones((6, 6, 6), np.float32), 2.0)
    prj.abs = lambda p_: p_
    s.reference_map = f
    r = rc.reference(prj, rj, s, poses={"cls": np.array([-1, -1], np.int16)}, n=2, log=lambda *a: None)
    assert r.map.shape == (6, 6, 6) and r.cls == 0


def test_reference_class_is_not_read_from_another_class_jobs_labels(monkeypatch, tmp_path):
    """With no reference_class the class map is that of the class most particles are in - by the labels of the
    reference job only. Poses from another job with classes carry that job's numbers: its largest class 5 gave class
    5 of the reference (another class's map without a word, or "no map for class 5"). Refused with the setting to
    choose; the reference's own labels (also through its symmetry expansion) and a poses job without classes of its
    own are read as before."""
    import types

    from celeris import jobs as J
    monkeypatch.setattr(J, "_reference_map", lambda rj, c: (np.zeros((4, 4, 4), np.float32), 1.0, c))

    def job(i, typ, **params):
        return types.SimpleNamespace(type=typ, params=params, status="finished", id=i, name=f"{i:03d}_{typ.lower()}")
    rj, other = job(1, "Class3D"), job(2, "HeteroRefine")
    expand, refine = job(3, "SymExpand", poses=rj), job(4, "Refine3D")
    # a Reconstruct of chosen classes keeps its poses job's labels and has no classes of its own: the labels are
    # those of the job behind it (also through a second Reconstruct, and a symmetry expansion)
    rec_other, rec_own = job(5, "Reconstruct", poses=other), job(6, "Reconstruct", poses="1:5")
    rec_chain = job(7, "Reconstruct", poses=job(8, "SymExpand", poses=rec_other))
    by_id = {}

    def find(j):                                # (a number that names no job: deleted - KeyError, as Project.job)
        if isinstance(j, (int, str)) and str(j) not in by_id:
            raise KeyError(f"no job {j!r}")
        return by_id.get(str(j), j)
    prj = types.SimpleNamespace(summary_of=lambda j: {}, job=find, abs=lambda p_: p_)
    by_id["1"] = rj
    # a Reconstruct whose poses job was deleted, and two that name each other: the trace stops at the Reconstruct,
    # whose saved labels are read as before
    rec_orphan = job(9, "Reconstruct", poses=99)
    rec_a, rec_b = job(10, "Reconstruct", poses=11), job(11, "Reconstruct", poses=10)
    by_id.update({"10": rec_a, "11": rec_b})
    s = types.SimpleNamespace(reference_class=0, reference_map="", classes=(), res_start_a=0)
    poses = {"cls": np.array([4, 4, 4, 0], np.int16)}

    def ref(qj):
        return rc.reference(prj, rj, s, poses=poses, n=4, log=lambda *a: None, poses_job=qj)
    with pytest.raises(ValueError, match="002_heterorefine, whose class numbers are its own.*reference_class"):
        ref(other)
    for carrier in (rec_other, rec_chain):
        with pytest.raises(ValueError, match="002_heterorefine, whose class numbers are its own.*reference_class"):
            ref(carrier)
    assert ref(rj).cls == 5 and ref(expand).cls == 5 and ref(refine).cls == 5 and ref(None).cls == 5
    assert ref(rec_own).cls == 5
    assert ref(rec_orphan).cls == 5 and ref(rec_a).cls == 5
    assert J.label_job(prj, rec_orphan) is rec_orphan and J.label_job(prj, rec_a) is rec_b
    s.reference_class = 2                       # the class chosen: the labels are not read
    assert ref(other).cls == 2
    s.reference_class = 0                       # an external start map replaces the class map: no class needed
    from celeris.maputil import write_mrc
    s.reference_map = str(tmp_path / "ext.mrc")
    write_mrc(s.reference_map, np.ones((6, 6, 6), np.float32), 2.0)
    r = ref(other)
    assert r.map.shape == (6, 6, 6) and r.cls == 0
    assert ref(rec_orphan).map.shape == (6, 6, 6)       # (never a KeyError for the deleted job with a map given)


def test_class3d_consensus_class_from_poses_with_unassigned_rows(monkeypatch):
    """Class3D's consensus map from its own poses job's classes: rows without a class (cls -1, StatePathway) are left
    out of the count (np.bincount raised on them)."""
    import types

    from celeris import class3d as c3
    from celeris import jobs as J
    got = []
    monkeypatch.setattr(J, "_reference_map", lambda rj, c: (got.append(c) or np.zeros((4, 4, 4), np.float32), 1.0, "m"))
    rj = types.SimpleNamespace(type="StatePathway", params={}, status="finished", id=7, name="007_statepathway")
    c3._consensus(rj, rj, {"cls": np.array([-1, -1, -1, 1, 1, 0], np.int16)}, log=lambda *a: None)
    c3._consensus(rj, rj, {"cls": np.array([-1, -1], np.int16)}, log=lambda *a: None)
    assert got == [2, 1]


def test_given_mask_turns_into_the_symmetry_frame_in_a_region_frame_too():
    """Refine3D with align_symmetry turns the start map and poses into the group's frame (sym_R); a given mask turned
    with them - except on re-centred images (a region frame), where it was only cut about the region's centre and
    masked another part of the turned map."""
    import torch
    from celeris.jobs_refine3d import moved_mask
    from celeris.symalign import apply_frame
    n = 24
    m = torch.zeros(n, n, n)
    m[10:14, 10:14, 15:20] = 1.0                        # off the axis along x
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # 90 deg about z
    A = torch.eye(3)[None]

    class Frame:                                        # a region frame whose cut is the identity here
        def mask(self, project, spec):
            return m.clone()
    want = apply_frame(m, A, R)[0].clamp(0, 1)
    assert float((want - m).abs().sum()) > 10           # the turn moves it
    for rf in (None, Frame()):
        got = moved_mask(None, m.clone(), "12", "C4", rf, None, R, A, 2.0, log=lambda *a: None)
        assert torch.allclose(got, want, atol=1e-5), rf
    assert moved_mask(None, m, "static", "C4", Frame(), None, R, A, 2.0) is m       # a static mask: as made
