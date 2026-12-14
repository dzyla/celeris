# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineChain: settings text, its own mask stays fixed, the rounds' order of stages and the stop rule, with the stage
jobs stubbed (each stage is an ordinary job with its own tests; here only the chain's bookkeeping, on the CPU)."""
import numpy as np
import pytest
import torch

from celeris import refinechain as rc


def test_options_parsed_and_refused():
    assert rc.options("") == {}
    assert rc.options("warp=true, sigma_c0_a=0.5") == {"warp": "true", "sigma_c0_a": "0.5"}
    with pytest.raises(ValueError):
        rc.options("warp")


class _J:
    def __init__(self, id_, typ, name=None):
        self.id, self.type, self.name = id_, typ, name or f"{id_:03d}_{typ}"
        self.params, self.status = {}, "finished"


class _P:
    """The few things the chain asks of a project."""

    def __init__(self):
        self.jobs = {1: _J(1, "Refine3D")}
        self.jobs[1].params = dict(sym="D2", n_iter=7, mask="auto")
        self.summaries = {1: dict(resolution_a=3.0)}
        self.final = None

    def job(self, ref):
        return ref if isinstance(ref, _J) else self.jobs[int(ref)]

    def summary_of(self, j):
        return self.summaries.get(self.job(j).id, {})

    def write_summary(self, job, s):
        self.summaries[job.id] = s

    def set_status(self, job, status, s):
        job.status = status
        self.final = s


def _chain(monkeypatch, means, settings):
    made = []
    prj = _P()
    prj.jobs[9] = job = _J(9, "RefineChain")
    job.params = dict(settings, refine=1)

    def child(project, parent, typ, inputs, s, label, log):
        j = _J(100 + len(made), typ)
        project.jobs[j.id] = j
        made.append((typ, dict(inputs), dict(s)))
        project.summaries[j.id] = dict(resolution_a=2.9)
        return j
    seq = iter(means)
    monkeypatch.setattr(rc, "_child", child)
    monkeypatch.setattr(rc, "_measure", lambda rj, mask, band, dev: dict(mean_fsc=next(seq), res_a=3.0, fsc05_a=3.5))
    monkeypatch.setattr(rc, "_start_mask", lambda project, rj: dict(map=np.ones((4, 4, 4)), apix=1.0))
    monkeypatch.setattr(rc, "_figure", lambda *a: None)
    rc.run_refine_chain.__wrapped__(prj, 9, log=lambda *a: None)
    return prj, made


def test_stages_in_order_and_stop_when_flat(monkeypatch):
    """Two rounds: CtfRefine -> Reconstruct -> Polish -> Refine3D twice; the second round's gain is below stop_gain; the
    Refine3D keeps the start's settings and symmetry, Polish gets warp; best = the highest mean."""
    prj, made = _chain(monkeypatch, [0.40, 0.45, 0.451], dict(rounds=5, warp=True, stop_gain=0.002))
    assert [m[0] for m in made] == ["CtfRefine", "Reconstruct", "Polish", "Refine3D"] * 2 + ["AttributeGains"]
    assert made[2][2]["warp"] is True
    assert made[3][2]["sym"] == "D2" and made[3][2]["n_iter"] == 7
    assert made[1][1]["poses"] == 1                                # the Reconstruct at the start's poses
    assert made[3][1]["particles"] == 102                          # the refinement of the polished particles
    s = prj.final
    assert s["best_round"] == 2 and len(s["rounds"]) == 3
    assert s["rounds"][1]["gain"] == pytest.approx(0.05)


def test_worse_round_keeps_the_best(monkeypatch):
    prj, made = _chain(monkeypatch, [0.40, 0.42, 0.41], dict(rounds=4))
    assert len(made) == 9 and made[-1][0] == "AttributeGains"
    assert made[-1][1] == dict(refine=103, start=1)                # the best round (1), not the last
    assert prj.final["best_round"] == 1


def test_only_one_stage(monkeypatch):
    _, made = _chain(monkeypatch, [0.40, 0.45], dict(rounds=1, polish=False, attribute=False))
    assert [m[0] for m in made] == ["CtfRefine", "Refine3D"]
    _, made = _chain(monkeypatch, [0.40, 0.45], dict(rounds=1, ctf=False, attribute=False))
    assert [m[0] for m in made] == ["Polish", "Refine3D"]
    assert torch.is_tensor(torch.zeros(1))


def test_gains_by_step_at_the_end(monkeypatch):
    """With a better round, an AttributeGains job takes the chain from the start to the best round apart (as run, the
    starting mask, the chain's band, the model given) and its steps and sentence go into the summary; no better round:
    none; when it fails, the chain still finishes and says so."""
    prj, made = _chain(monkeypatch, [0.40, 0.45], dict(rounds=1, model="6cvm"))
    typ, inputs, s = made[-1]
    assert typ == "AttributeGains" and inputs == dict(refine=103, start=1)
    assert s["order"] == "as_run" and s["mask"] == "start" and s["model"] == "6cvm"
    assert (s["band_lo_a"], s["band_hi_a"]) == tuple(prj.final["band_a"])
    assert prj.final["attribution"]["job"] == "104_AttributeGains"
    _, made = _chain(monkeypatch, [0.40, 0.39], dict(rounds=1))
    assert "AttributeGains" not in [m[0] for m in made]

    def child(project, parent, typ, inputs, s, label, log):
        if typ == "AttributeGains":
            raise RuntimeError("j9 ended failed")
        j = _J(100 + len(project.jobs), typ)
        project.jobs[j.id] = j
        project.summaries[j.id] = dict(resolution_a=2.9)
        return j
    prj = _P()
    prj.jobs[9] = job = _J(9, "RefineChain")
    job.params = dict(rounds=1, refine=1)
    seq = iter([0.40, 0.45])
    monkeypatch.setattr(rc, "_child", child)
    monkeypatch.setattr(rc, "_measure", lambda rj, mask, band, dev: dict(mean_fsc=next(seq), res_a=3.0, fsc05_a=3.5))
    rc.run_refine_chain.__wrapped__(prj, 9, log=lambda *a: None)
    assert prj.final["best_round"] == 1 and prj.final["attribution"] == dict(error="j9 ended failed")
    assert any("gains by step were not measured" in w for w in prj.final["warnings"])


def test_compromised_round_not_chosen(monkeypatch):
    """The best round is the highest mean among rounds whose half sets are not compromised; the chain says so and
    carries the winner's record (U05)."""
    status = iter(["compromised", "verified"])
    prj = _P()
    prj.summaries[1]["validation"] = dict(status="verified", summary="kept apart", reasons=[])
    orig = rc._status
    monkeypatch.setattr(rc, "_status", lambda project, rj: orig(project, rj) if rj.id == 1 else next(status))
    prj.jobs[9] = job = _J(9, "RefineChain")
    job.params = dict(rounds=2, stop_gain=-1.0, refine=1)
    seq = iter([0.40, 0.50, 0.45])
    monkeypatch.setattr(rc, "_child", lambda project, parent, typ, inputs, s, label, log: (
        project.jobs.setdefault(100 + len(project.jobs), _J(100 + len(project.jobs), typ))))
    monkeypatch.setattr(rc, "_measure", lambda rj, mask, band, dev: dict(mean_fsc=next(seq), res_a=3.0, fsc05_a=3.5))
    monkeypatch.setattr(rc, "_start_mask", lambda project, rj: dict(map=np.ones((4, 4, 4)), apix=1.0))
    monkeypatch.setattr(rc, "_figure", lambda *a: None)
    rc.run_refine_chain.__wrapped__(prj, 9, log=lambda *a: None)
    s = prj.final
    assert [r["validation"] for r in s["rounds"]] == ["verified", "compromised", "verified"]
    assert s["best_round"] == 2                                    # round 1 had the highest mean, but compromised
    assert "not compromised" in s["best_by"] and "round 1" in s["best_by"]
    assert s["validation"]["status"] == "unknown"                  # the stub's round-2 job has no record of its own
    assert s["validation"]["carried_from"] == s["best_refine"] and s["validation"]["chosen_by"] == s["best_by"]


# ------------------------------------------------------------------ the real child-creation path (jobs.new_job)
N = 40


def _poses(n, rng):
    return dict(uid=np.arange(n, dtype=np.int64), rot=rng.uniform(-180, 180, n).astype(np.float32),
                tilt=np.full(n, 90.0, np.float32), psi=rng.uniform(-180, 180, n).astype(np.float32),
                shift_x_a=np.zeros(n, np.float32), shift_y_a=np.zeros(n, np.float32),
                half=(np.arange(n) % 2).astype(np.uint8), fit=np.ones(n, np.float32))


HELICAL = dict(helical_rise_a=1.408, helical_twist_deg=22.03, helical_sym="C2", helical_z_percentage=0.25,
               helical_outer_a=180.0, helical_search=True, helical_tilt_range_deg=12.0, helical_psi_range_deg=8.0,
               helical_shift_a=4.0, helical_start="cylinder", helical_lock_iters=8, helical_lock_res_a=10.0,
               helical_start_seed=3, helical_register=True, helical_sigma_tilt_deg=2.0, helical_sigma_psi_deg=3.0,
               helical_sigma_shift_a=1.5, helical_smooth=True, helical_sigma_phase_deg=4.0)


@pytest.fixture()
def R(tmp_path):
    """A catalog: Extract -> Select -> a finished Refine3D (helical or not, with a validation record), a MaskCreate and
    a LocalRefine. Nothing runs; the stage jobs are made by the real jobs.new_job, their runs stubbed."""
    from celeris import jobs, jobspec
    from celeris.project import Project
    rng = np.random.default_rng(0)
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=24, out_apix=2.0, box_a_used=48.0, particle_a=30.0,
                                     dark=True), [], "fake")
    prj.table(ex, "particles").write(dict(uid=np.arange(N, dtype=np.int64), x_a=np.arange(N, dtype=np.float32) * 100,
                                          y_a=np.zeros(N, np.float32)), np.ones(N, np.uint32))
    prj.set_status(ex, "finished", dict(particles=N, box=24))
    mask = prj.new_job("MaskCreate", dict(map=None), [], "m")
    prj.set_status(mask, "finished", {})

    def refine(label, **st):
        r = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=ex.id) | st, [ex], label)
        prj.table(r, "particles").write(_poses(N, rng), np.ones(N, np.uint32))
        summ = dict(resolution_a=3.2, particles=N, box=24, apix=2.0,
                    validation=dict(status="verified", summary="Half sets kept apart.", reasons=[]))
        if st.get("helical_rise_a"):
            summ["helical"] = dict(rise_a=1.3997, twist_deg=22.036, outer_diameter_a=180.0)
        prj.set_status(r, "finished", summ)
        return r
    spa = refine("spa", sym="D2", n_iter=7, mask=str(mask.id), local_reg=True, marginalize=4, pad=1, wiener=1.0,
                 diameter_a=40.0, max_res_a=3.0, particle_scale=True, global_iters=3, res_start_a=30.0, scratch="on")
    hel = refine("hel", n_iter=20, sym="C1", **HELICAL)
    lr = prj.new_job("LocalRefine", dict(particles=ex.id, poses=spa.id, mask=mask.id, reference=spa.id), [ex, spa, mask],
                     "lr")
    prj.table(lr, "particles").write(_poses(N, rng), np.ones(N, np.uint32))
    prj.set_status(lr, "finished", dict(resolution_a=3.4, particles=N))
    return dict(prj=prj, ex=ex, spa=spa, hel=hel, lr=lr, mask=mask)


def _run_chain(monkeypatch, prj, start, settings, means=None):
    """A RefineChain made by jobs.new_job and run by its real run function: the stage jobs come from jobs.new_job (their
    make() functions, the catalog); only their runs (and the chain's map measurements) are stubbed. Returns the made
    jobs in order and the scratch scopes each stage ran in."""
    from celeris import jobs, scheduler, scratch
    made, scopes = [], []
    seq = iter(means or [0.40, 0.45, 0.46, 0.47])

    def run_job(project, j, log=print, auto_select=True):
        j = project.job(j.id)
        made.append(j)
        scopes.append(list(scratch._scopes))          # the chain's scope set aside: the stage opens its own
        summ = dict(resolution_a=3.0, particles=N)
        if j.type == "Refine3D":
            summ["validation"] = dict(status="verified", summary="Half sets kept apart.", reasons=[])
            if j.params.get("helical_rise_a"):
                summ["helical"] = dict(rise_a=j.params["helical_rise_a"], twist_deg=j.params["helical_twist_deg"])
        project.set_status(j, "finished", summ)
    monkeypatch.setattr(scheduler, "run_job", run_job)
    monkeypatch.setattr(rc, "_measure", lambda rj, mask, band, dev: dict(mean_fsc=next(seq), res_a=3.0, fsc05_a=3.5))
    monkeypatch.setattr(rc, "_start_mask", lambda project, rj: dict(map=np.ones((4, 4, 4)), apix=2.0))
    monkeypatch.setattr(rc, "_figure", lambda *a: None)
    chain = jobs.new_job(prj, "RefineChain", {"refine": start.id}, settings)
    rc.run_refine_chain(prj, chain.id, log=lambda *a: None)
    return made, scopes, prj.summary_of(chain)


def test_helical_start_carries_its_model(R, monkeypatch):
    """U01: a chain from a helical Refine3D gives its Refine3D rounds every helical setting, the refined rise / twist,
    a map start (never a new cylinder / lattice start, no joined iterations), the same as a helical continuation queued
    by hand; CtfRefine gets the chain's scratch."""
    from celeris import jobs
    from celeris.jobspec import params_of
    prj, hel, ex = R["prj"], R["hel"], R["ex"]
    made, _, summ = _run_chain(monkeypatch, prj, hel, dict(rounds=2, polish=False, stop_gain=-1.0, scratch="off"))
    assert [j.type for j in made] == ["CtfRefine", "Refine3D"] * 2 + ["AttributeGains"]
    r1 = made[1].params
    assert r1["helical_rise_a"] == pytest.approx(1.3997) and r1["helical_twist_deg"] == pytest.approx(22.036)
    assert r1["helical_start"] == "map" and r1["helical_lock_iters"] == 0
    for k, v in HELICAL.items():
        if k not in ("helical_rise_a", "helical_twist_deg", "helical_start", "helical_lock_iters",
                     "helical_lock_res_a", "helical_start_seed"):
            assert r1[k] == v, k
    assert r1["sym"] == "C1" and r1["n_iter"] == 20 and r1["poses"] == hel.id and r1["particles"] == made[0].id
    assert made[0].params["scratch"] == "off" and r1["scratch"] == "off"
    assert made[3].params["poses"] == made[1].id                       # round 2 from round 1's helical map and poses
    # the same continuation queued by hand: Refine3D from the CTF refinement, the start's settings, its refined screw
    hand = params_of(jobs.Refine3DSettings()) | {k: hel.params[k] for k in hel.params if k.startswith("helical_")}
    hand.update(helical_rise_a=1.3997, helical_twist_deg=22.036, helical_start="map", helical_lock_iters=0,
                n_iter=20)
    manual = jobs.new_job(prj, "Refine3D", {"particles": made[0].id, "poses": hel.id, "reference": hel.id},
                          {k: v for k, v in hand.items() if k not in ("gpus", "scratch", "settings_version")})
    for k in hand:
        if k.startswith("helical_") and k not in ("helical_lock_res_a", "helical_start_seed"):
            assert made[1].params[k] == manual.params[k], k
    assert summ["validation"]["status"] == "verified" and summ["validation"]["carried_from"] == summ["best_refine"]


def test_helical_start_with_reconstruct_refused_before_any_job(R, monkeypatch):
    """U01: CtfRefine + Polish needs a Reconstruct between them, which cannot impose helical symmetry: refused when the
    chain is made, and again at run time before any stage job exists."""
    from celeris import jobs, scheduler
    prj, hel = R["prj"], R["hel"]
    n0 = len(prj.jobs())
    with pytest.raises(ValueError, match="helical symmetry"):
        jobs.new_job(prj, "RefineChain", {"refine": hel.id}, dict(rounds=1))
    assert len(prj.jobs()) == n0
    chain = prj.new_job("RefineChain", dict(params_of_chain(), refine=hel.id), [hel], "old")   # made before the check
    monkeypatch.setattr(scheduler, "run_job", lambda *a, **k: pytest.fail("no stage job may run"))
    with pytest.raises(ValueError, match="helical symmetry"):
        rc.run_refine_chain(prj, chain.id, log=lambda *a: None)
    assert len(prj.jobs()) == n0 + 1                                   # only the chain itself
    with pytest.raises(ValueError, match="helical_start"):           # nor a restart from a cylinder by the options
        jobs.new_job(prj, "RefineChain", {"refine": hel.id}, dict(polish=False, refine_options="helical_start=cylinder"))


def params_of_chain(**kw):
    from celeris.jobspec import params_of
    return params_of(rc.RefineChainSettings(**kw))


def test_other_start_types_refused_before_any_job(R, monkeypatch):
    """U01: a LocalRefine (or any non-Refine3D) start is refused - by the input, by make(), and by the run function for a
    chain made earlier - before any stage job exists: never SPA defaults in its place."""
    from celeris import jobs, scheduler
    prj, lr = R["prj"], R["lr"]
    n0 = len(prj.jobs())
    with pytest.raises(ValueError, match="Refine3D"):
        jobs.new_job(prj, "RefineChain", {"refine": lr.id}, {})
    with pytest.raises(ValueError, match="continues a Refine3D"):
        rc.refine_chain_job(prj, lr.id, rc.RefineChainSettings())
    chain = prj.new_job("RefineChain", dict(params_of_chain(), refine=lr.id), [lr], "old")
    monkeypatch.setattr(scheduler, "run_job", lambda *a, **k: pytest.fail("no stage job may run"))
    with pytest.raises(ValueError, match="continues a Refine3D"):
        rc.run_refine_chain(prj, chain.id, log=lambda *a: None)
    assert len(prj.jobs()) == n0 + 1


def test_spa_start_model_and_scratch_reach_every_stage(R, monkeypatch):
    """U01 / U04: an SPA chain gives Refine3D the start's model settings (not how it started: global search, res_start),
    the Reconstruct the same symmetry, mask, box and regulariser; the chain's scratch reaches CtfRefine, Reconstruct and
    Refine3D unless a stage's options name their own, and each stage runs in its own scratch scope."""
    prj, spa, mask = R["prj"], R["spa"], R["mask"]
    made, scopes, summ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, scratch="off", ctf_options="scratch=on"))
    assert [j.type for j in made] == ["CtfRefine", "Reconstruct", "Polish", "Refine3D", "AttributeGains"]
    c, rec, pol, ref, ga = (j.params for j in made)
    assert (ga["refine"], ga["start"], ga["order"], ga["scratch"]) == (made[3].id, spa.id, "as_run", "off")
    assert c["scratch"] == "on"                                       # the stage's own option wins
    assert rec["scratch"] == "off" and ref["scratch"] == "off"         # the chain's, not the start's "on"
    assert "scratch" not in pol                                       # Polish has no scratch setting
    assert (rec["sym"], rec["mask"], rec["pad"], rec["wiener"], rec["diameter_a"], rec["max_res_a"], rec["sharpen"]) == \
        ("D2", str(mask.id), 1, 1.0, 40.0, 3.0, False)
    assert (ref["sym"], ref["mask"], ref["local_reg"], ref["marginalize"], ref["particle_scale"], ref["n_iter"]) == \
        ("D2", str(mask.id), True, 4, True, 7)
    assert ref["global_iters"] == 0 and ref["res_start_a"] == 0.0      # how the start began is not repeated
    assert all(s == [] for s in scopes)                                # never inside the chain's scope
    assert summ["validation"]["status"] == "verified"


def test_chain_ewald_reaches_refine_and_reconstruct(R, monkeypatch):
    """ewald: as the start (no ewald written), or the chosen mode in every round's Refine3D and in the Reconstruct
    Polish fits against; an ewald in refine_options wins for the Refine3D jobs; an unknown mode is refused."""
    prj, spa = R["prj"], R["spa"]
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1))
    rec, ref = made[1].params, made[3].params
    assert ref.get("ewald", "off") == spa.params.get("ewald", "off") and rec.get("ewald", "off") == "off"
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, ewald="auto"))
    assert made[1].params["ewald"] == "auto" and made[3].params["ewald"] == "auto"
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, ewald="both", refine_options="ewald=-1"))
    assert made[1].params["ewald"] == "both" and made[3].params["ewald"] == "-1"
    with pytest.raises(ValueError, match="ewald"):
        rc.stage_settings(prj, spa, rc.RefineChainSettings(ewald="sideways"))


def test_chain_polish_options_warp_wins_and_band_refused(R, monkeypatch):
    """A warp=... in polish_options wins over the chain's warp (it was silently replaced by it), as every stage option
    does; a band whose low end is not coarser than its high end (NaN gains, never stopping) is refused when made."""
    prj, spa = R["prj"], R["spa"]
    st = rc.stage_settings(prj, spa, rc.RefineChainSettings(warp=False, polish_options="warp=true"))
    assert str(st["Polish"]["warp"]).lower() == "true"                  # (coerced when the job is made)
    assert rc.stage_settings(prj, spa, rc.RefineChainSettings(warp=True))["Polish"]["warp"] is True
    with pytest.raises(ValueError, match="band_lo_a"):
        rc.refine_chain_job(prj, spa, rc.RefineChainSettings(band_lo_a=3.0, band_hi_a=4.0))


def test_chain_stage_settings_checked_before_any_job(R):
    """The stage jobs' own make checks run in stage_settings (they ran when round 1 made the stage, after CtfRefine and
    Reconstruct): an empty CtfRefine band, Polish joint_rounds or defocus_frames without warp."""
    prj, spa = R["prj"], R["spa"]
    for opts, word in ((dict(ctf_options="res_lo_a=3,res_hi_a=4"), "res_lo_a"),
                       (dict(polish_options="joint_rounds=2"), "joint_rounds"),
                       (dict(polish_options="defocus_frames=plane"), "defocus_frames")):
        with pytest.raises(ValueError, match=word):
            rc.stage_settings(prj, spa, rc.RefineChainSettings(**opts))
    rc.stage_settings(prj, spa, rc.RefineChainSettings(warp=True, polish_options="defocus_frames=plane"))
    # a stage the chain does not run is not judged
    rc.stage_settings(prj, spa, rc.RefineChainSettings(ctf=False, ctf_options="res_lo_a=3,res_hi_a=4"))
    rc.stage_settings(prj, spa, rc.RefineChainSettings(polish=False, polish_options="joint_rounds=2"))
    # the Refine3D rounds' WHEN check: mask_tighten with a mask that does not take it, refused before round 1
    with pytest.raises(ValueError, match="mask_tighten"):
        rc.stage_settings(prj, spa, rc.RefineChainSettings(refine_options="mask=12,mask_tighten=auto"))


def test_every_registered_type_can_be_made():
    """A job type the catalog refuses fails only when a job is made: the stubs above do not reach it."""
    from celeris import jobs, project
    assert "RefineChain" in jobs.registry()
    missing = [t for t in jobs.registry() if t not in project.JOB_TYPES]
    assert not missing, missing


def test_chain_gpus_only_to_stages_that_take_them(monkeypatch):
    """A chain run with gpus "0,2" hands them to the stages that have the setting: CtfRefine / Reconstruct / Refine3D and
    Polish (its movies shared among them since it became a SHARED_GPU type; before it had no gpus setting and was refused:
    "unknown settings for PolishSettings: ['gpus']"). A stage type without the setting gets nothing."""
    from celeris import jobs, scheduler, engine
    from celeris.jobspec import coerce
    made, byid = {}, {}

    class _Prj:
        def update_params(self, j, **k):
            pass

        def job(self, ref):
            return byid[ref]

    def new_job(project, typ, inputs, settings, label):
        coerce(jobs.registry()[typ].settings, settings)           # what new_job refused
        made[typ] = dict(settings)
        j = _J(len(made) + 10, typ)
        byid[j.id] = j
        return j

    monkeypatch.setattr(jobs, "new_job", new_job)
    monkeypatch.setattr(scheduler, "run_job", lambda *a, **k: None)
    monkeypatch.setattr(engine, "release_cache", lambda: None)
    parent = _J(1, "RefineChain")
    parent.params = {"gpus": "0,2"}
    for typ in ("CtfRefine", "Reconstruct", "Polish", "Refine3D", "Sharpen"):
        rc._child(_Prj(), parent, typ, {}, {}, "t", lambda *a: None)
    assert made["Polish"]["gpus"] == "0,2"
    from celeris import scheduler as sch
    assert "Polish" in sch.SHARED_GPU and "Polish" not in sch.ONE_GPU      # the queue gives it the two GPUs
    for typ in ("CtfRefine", "Reconstruct", "Refine3D"):
        if "gpus" in rc._fields(typ):
            assert made[typ]["gpus"] == "0,2"
    assert "gpus" not in rc._fields("Sharpen") and "gpus" not in made["Sharpen"]


def test_chain_polish_writes_compressed_int8(R, monkeypatch):
    """The rounds' Polish jobs write int8-zstd stacks by default (plain int8 without a zstd library); a
    particle_format in polish_options wins; "project" leaves the project's setting; a chain made before the setting
    existed (settings version 1) keeps the project's format."""
    from celeris import jobspec, particlestore
    prj, spa = R["prj"], R["spa"]
    try:
        particlestore.zstd_codec()
        want = "int8-zstd"
    except RuntimeError:
        want = "int8"
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1))
    assert made[2].type == "Polish" and made[2].params["particle_format"] == want
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, polish_options="particle_format=mrcs"))
    assert made[2].params["particle_format"] == "mrcs"
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, particle_format="project"))
    assert made[2].params["particle_format"] == particlestore.project_format(prj)

    def no_zstd():
        raise RuntimeError("no zstd")
    monkeypatch.setattr(particlestore, "zstd_codec", no_zstd)
    assert rc.polish_format("int8-zstd") == "int8"
    made, _, _ = _run_chain(monkeypatch, prj, spa, dict(rounds=1, polish_options="particle_format=int8-zstd"))
    assert made[2].params["particle_format"] == "int8"        # a stage option goes through the same check and fallback
    with pytest.raises(ValueError, match="particle format"):
        rc.polish_format("jpeg")
    old = dict(jobspec.params_of(rc.RefineChainSettings()), settings_version=1)
    del old["particle_format"]
    from types import SimpleNamespace
    assert jobspec.settings_of(SimpleNamespace(params=old), rc.RefineChainSettings).particle_format == "project"


def test_chain_polish_options_warp_wins():
    """A warp=... in polish_options wins over the chain's warp, as every stage option does."""
    from celeris.jobspec import settings_of

    class J:
        def __init__(self, params):
            self.params = params
    new = settings_of(J(dict(warp=False, polish_options="warp=true", settings_version=2)), rc.RefineChainSettings)
    assert rc.options(new.polish_options) == {"warp": "true"}
