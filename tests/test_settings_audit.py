# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Settings audit: settings a user can set that did not work as offered are refused at the form (make /
coerce, before any particle is read), say when they fall back, or carry help that matches the code. No GPU."""
import pytest

from celeris import jobs


def test_refine3d_noise_start_refused_for_helical_at_make():
    """noise_start reads the background outside the particle; a filament has none. run_refine3d refused it only after
    the particles had loaded: check_refine3d (refine3d_job, RefineChain) refuses it first."""
    R = jobs.Refine3DSettings
    with pytest.raises(ValueError, match="noise_start"):
        jobs.check_refine3d(R(helical_rise_a=4.75, helical_twist_deg=-1.4, noise_start=True))
    jobs.check_refine3d(R(noise_start=True))                                  # single particles: still allowed
    jobs.check_refine3d(R(helical_rise_a=4.75, helical_twist_deg=-1.4))


def test_templatematch_membrane_traces_with_its_own_settings(monkeypatch):
    """TemplateMatch membrane edge / face / both trace through pipeline._membranes, which read Pick's
    membrane_threshold / membrane_min_length_a: TemplateMatchSettings has neither (AttributeError on the first
    micrograph). The trace now takes Pick's defaults there, and a Pick's own values still."""
    from celeris import membranes2d as m2
    from celeris import pipeline as pl
    from celeris import tm2d
    from celeris.engine import Optics
    seen = []
    from celeris import pipeline_jobs, pipeline_movie  # (split: patched where used)
    for _mod in (pl, pipeline_jobs, pipeline_movie):
        monkeypatch.setattr(_mod, "optics_of", lambda project, job: Optics(300.0, 2.7, 0.07))
    monkeypatch.setattr(m2, "trace", lambda img, apix, ctf, optics, p, veto=None: seen.append(p) or "traced")
    monkeypatch.setattr(m2, "veto_from_regions", lambda rm: None)
    s = tm2d.TemplateMatchSettings(membrane="edge")
    assert pl._membranes(None, None, s, None, 1, None, 2.0, None, rm=object()) == "traced"
    assert seen[-1].select == 1.0 and seen[-1].min_length_a == m2.TraceParams().min_length_a
    ps = pl.PickSettings(diameter_a=100.0, membrane="avoid", membrane_threshold=2.0, membrane_min_length_a=500.0)
    pl._membranes(None, None, ps, None, 1, None, 2.0, None, rm=object())
    assert seen[-1].select == 2.0 and seen[-1].min_length_a == 500.0


def test_fixed_choices_refused_at_coerce():
    """A text setting whose form offers fixed choices (uimeta choices, not free) takes those words only: before, coerce
    stored any word and each job read an unknown one its own way (Refine3D noise_model "Residual" ran unweighted white
    noise; Curate mode, Subtract scale, MultiBody prior ... ran another branch; Extract export failed after the run).
    Another case or spaces get the offered spelling; a former switch's / ewald's old words still pass (accepts); the
    default always passes; every built-in preset and every default still coerces."""
    from celeris import jobpresets, jobspec, moviejobs
    reg = {**moviejobs.movie_registry(), **jobs.registry()}
    R = reg["Refine3D"].settings
    assert jobspec.coerce(R, {"noise_model": " Residual"}) == {"noise_model": "residual"}
    with pytest.raises(ValueError, match=r"noise_model: 'resid' is not one of the choices \(residual, white\)"):
        jobspec.coerce(R, {"noise_model": "resid"})
    assert jobspec.coerce(R, {"ewald": "0"}) == {"ewald": "0"}                  # ewald.mode's old spellings
    assert jobspec.coerce(reg["FitModel"].settings, {"morph": "true"}) == {"morph": "true"}   # modelfit.morph_mode
    with pytest.raises(ValueError, match="scale"):
        jobspec.coerce(reg["Subtract"].settings, {"scale": "amplitudes"})
    assert jobspec.coerce(reg["Extract"].settings, {"dark": "True"}) == {"dark": "True"}   # (a bool choice: as given)
    assert jobspec.coerce(reg["Extract"].settings, {"export": "relion, CryoSPARC"}) == {"export": ("relion", "cryosparc")}
    with pytest.raises(ValueError, match="export"):         # (failed after the whole extraction: export.py ValueError)
        jobspec.coerce(reg["Extract"].settings, {"export": "relion,star"})
    assert "noise_model" in jobspec.fixed_choices(R) and "fulcrum" not in jobspec.fixed_choices(
        reg["LocalRefine"].settings)                                            # free text: not checked
    for p in jobpresets.BUILTIN:
        jobspec.coerce(reg[p["type"]].settings, p["values"])
    for t, sp in reg.items():
        for f in jobspec.schema(sp.settings):
            if f["kind"] == "str" and isinstance(f["default"], str) and not f.get("unsupported"):
                jobspec.coerce(sp.settings, {f["name"]: f["default"]})


def test_settings_only_refusals_at_make():
    """Values that failed (or silently did something else) only inside the run are refused when the job is made,
    before any input is read (project None: nothing of it is touched)."""
    from celeris import denmod, multibody, pipeline, sieve, subtract, tomo_ctfrefine, tomo_io
    cases = [
        (lambda: pipeline.motion_job(None, None, pipeline.MotionSettings(apix=1.0, first_frame=10, last_frame=5)),
         "first_frame"),
        (lambda: pipeline.motion_job(None, None, pipeline.MotionSettings(apix=1.0, gain="g.mrc", gain_base="b.mrc")),
         "gain_base"),
        (lambda: denmod.density_modify_job(None, 1, denmod.DensityModifySettings(components=0)), "components"),
        (lambda: multibody.multibody_job(None, 1, 2, s=multibody.MultiBodySettings(body_masks=(3, 4),
                                                                                    motion_check=False)), "motion_check"),
        (lambda: subtract.subtract_job(None, 1, 2, 3, subtract.SubtractSettings(res_lo_a=0.0)), "res_lo_a"),
        (lambda: subtract.subtract_job(None, 1, 2, 3, subtract.SubtractSettings(res_a=8.0, res_lo_a=6.0)), "res_lo_a"),
        (lambda: sieve.sieve_job(None, 1, sieve.SieveSettings(highpass_start_a=20.0, highpass_end_a=40.0)),
         "highpass_end_a"),
        (lambda: tomo_ctfrefine.tomo_polish_job(None, 1, 2, tomo_ctfrefine.TomoPolishSettings(max_grid=4)), "max_grid"),
        (lambda: tomo_io.tomo_import_job(None, tomo_io.TomoImportSettings(hand=0)), "hand"),
    ]
    for make, word in cases:
        with pytest.raises(ValueError, match=word):
            make()


def test_tomo_ctf_and_polish_scratch_unsupported():
    """TomoCtfRefine / TomoPolish read the tilt-series images themselves, never particle stacks through scratch: their
    scratch setting did nothing. Off the form, a value other than the default refused; old jobs build as before."""
    from celeris import jobspec, tomo_ctfrefine, uimeta
    from celeris.tomojobs import tomo_registry
    reg = tomo_registry()
    out = {d["type"]: d for d in uimeta.annotate([jobspec.describe(reg[t]) for t in ("TomoCtfRefine", "TomoPolish")])}
    for t, cls in (("TomoCtfRefine", tomo_ctfrefine.TomoCtfRefineSettings),
                   ("TomoPolish", tomo_ctfrefine.TomoPolishSettings)):
        assert "scratch" not in {f["name"] for f in out[t]["settings"]}
        with pytest.raises(ValueError, match="scratch"):
            jobspec.coerce(cls, {"scratch": "on"})
        assert jobspec.coerce(cls, {"scratch": "auto"}) == {"scratch": "auto"}
        assert cls(scratch="on").scratch == "on"                         # an old job's value still builds


def test_older_api_spellings_still_coerce():
    """The choice check must not refuse spellings the run-time readers take (uimeta.ACCEPTS, each read off its parser):
    Refine3D large_set True (jobs.large_on), FitModel morph_half "off", ModelMorph fit_half "0", TomoMotionCtf flip_y
    "true", InitialModel sgd_center "1" / mask "dynamic", Extract dark "yes" ... - and each reader takes the value."""
    from celeris import jobspec, moviejobs, modelfit, modelmorph, sgd3d
    from celeris.pipeline import resolve_dark
    from celeris.tomo_preprocess import frames_flipped
    reg = {**moviejobs.movie_registry(), **jobs.registry()}
    for t, k, v in (("Refine3D", "large_set", True), ("FitModel", "morph_half", "off"), ("ModelMorph", "fit_half", "0"),
                    ("TomoMotionCtf", "flip_y", "true"), ("InitialModel", "sgd_center", "1"),
                    ("InitialModel", "mask", "dynamic"), ("Extract", "dark", "yes"), ("FitModel", "truncate", "")):
        out = jobspec.coerce(reg[t].settings, {k: v})
        assert k in out or v == "", (t, k)
    assert jobs.large_on("true", 10) and not jobs.large_on("0", 10 ** 6)
    assert modelfit.morph_work_half("off", True) == 0 and modelmorph.fit_work_half("0", True) == 0
    assert frames_flipped("true", []) and sgd3d.centring("1")["center"] and resolve_dark("yes") is True


def test_number_ranges_refused_at_coerce():
    """uimeta.BOUNDS: number settings with a range (a share, a quantile, the 0 / 1 / 2 padding, a step > 0) are refused
    outside it at coerce - they passed and failed (or ran wrongly) inside the run. Defaults and presets lie inside."""
    from celeris import jobpresets, jobspec, moviejobs
    reg = {**moviejobs.movie_registry(), **jobs.registry()}
    cases = [("MapScore", "quantile", 1.5, "in \\[0, 1\\]"), ("Refine3D", "pad", 7, "in \\[0, 2\\]"),
             ("Reconstruct", "pad", -1, "pad"), ("TomoPick", "normal_sign", 5, "\\[-1, 1\\]"),
             ("CtfRefine", "step_a", 0, "more than 0"), ("Sharpen", "edge_shells", 0, "at least 1"),
             ("LocalRefine", "drop_frac", 1.0, "drop_frac"), ("MapScore", "psi_step", 0, "more than 0")]
    for t, k, v, msg in cases:
        with pytest.raises(ValueError, match=msg):
            jobspec.coerce(reg[t].settings, {k: v})
    assert jobspec.coerce(reg["Refine3D"].settings, {"pad": 2, "drop_frac": 0.1}) == {"pad": 2, "drop_frac": 0.1}
    for p in jobpresets.BUILTIN:
        jobspec.coerce(reg[p["type"]].settings, p["values"])
    for t, sp in reg.items():
        b = jobspec.bounds_of(sp.settings)
        for f in jobspec.schema(sp.settings):
            if f["name"] in b and not f.get("unsupported"):
                jobspec.coerce(sp.settings, {f["name"]: f["default"]})


def test_settings_that_act_in_one_mode_only():
    """uimeta.WHEN: a setting that acts only when another has some values (TomoPick's learned / spheres / membrane /
    star settings, LocalRefine mask_tighten with a dynamic mask) is refused with a non-default value elsewhere - it did
    nothing there - and the form shows its row only in its mode (dash.js formWhen, sending the default otherwise).
    Every built-in preset passes."""
    import os
    from celeris import jobpresets, jobspec, moviejobs, uimeta
    from celeris.tomo_pick import TomoPickSettings
    from celeris.subtract import LocalRefineSettings
    assert "learned" in jobspec.when_refusal("TomoPick", TomoPickSettings(mode="template", steps=500))
    assert jobspec.when_refusal("TomoPick", TomoPickSettings(mode="learned", steps=500)) is None
    assert jobspec.when_refusal("TomoPick", TomoPickSettings(mode="filament_net", positives="12")) is None
    assert "spheres" in jobspec.when_refusal("TomoPick", TomoPickSettings(mode="blob", radius_max_a=300.0))
    assert "dynamic" in jobspec.when_refusal("LocalRefine", LocalRefineSettings(mask="static", mask_tighten="peak"))
    assert jobspec.when_refusal("LocalRefine", LocalRefineSettings(mask="dynamic", mask_tighten="peak")) is None
    assert jobspec.when_refusal("TomoPick", TomoPickSettings()) is None
    from celeris.deeppick import DeepPickSettings
    assert "network" in jobspec.when_refusal("DeepPick", DeepPickSettings(network=12, steps=4000))
    assert jobspec.when_refusal("DeepPick", DeepPickSettings(steps=4000)) is None
    copied = jobspec.when_reset("DeepPick", DeepPickSettings, dict(network=12, steps=4000, threshold=0.5))
    assert copied == dict(network=12, steps=0, threshold=0.5)      # a Live swap to a trained picker: not refused
    reg = {**moviejobs.movie_registry(), **jobs.registry()}
    for p in jobpresets.BUILTIN:
        cls = reg[p["type"]].settings
        req = {"apix": 1.0} if p["type"] == "MotionCtf" else {}            # (its one required setting)
        assert jobspec.when_refusal(p["type"], cls(**{**req, **jobspec.coerce(cls, p["values"])})) is None, p["name"]
    for (t, k), (c, vals) in uimeta.WHEN.items():
        names = {s["name"] for s in jobspec.schema(reg[t].settings)}
        assert k in names and c in names and uimeta.TYPES[t]["fields"][k]["when"]["values"] == list(vals)
    dash = open(os.path.join(os.path.dirname(uimeta.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert "formWhen(t, edit);" in dash and "if (!whenOn(f) && !(f.ref && edit)) val =" in dash


def test_refocus_refused_with_ewald_or_helical_at_make():
    """refocus_a with the Ewald correction or a helix was refused in session_3d, at run: now when the job is made."""
    R = jobs.Refine3DSettings
    with pytest.raises(ValueError, match="Ewald"):
        jobs.check_refine3d(R(refocus_a=200.0, ewald="+1"))
    with pytest.raises(ValueError, match="helical"):
        jobs.check_refine3d(R(refocus_a=200.0, helical_rise_a=4.75, helical_twist_deg=-1.4))
    jobs.check_refine3d(R(refocus_a=200.0))


def test_initial_model_combinations_refused_at_make():
    """InitialModel start_check with several models was skipped, unsaid: refused when the job is made (before any
    input is read)."""
    S = jobs.InitialModelSettings
    with pytest.raises(ValueError, match="start_check"):
        jobs.initial_model_job(None, 1, S(n_models=2, start_check=True))


def test_initial_model_seeds_joint_refused_old_jobs_read():
    """seeds joint is refused at coerce (form, MCP, api, presets) and at make; an older job's stored seeds joint still
    reads as settings (its results open)."""
    from types import SimpleNamespace

    from celeris import uimeta
    from celeris.jobs_initial import SEEDS_JOINT
    from celeris.jobspec import coerce
    S = jobs.InitialModelSettings
    for v in ("joint", " Joint "):
        with pytest.raises(ValueError) as e:
            coerce(S, dict(n_models=2, seeds=v))
        assert str(e.value) == SEEDS_JOINT
    with pytest.raises(ValueError, match="seeds joint is not available"):
        jobs.initial_model_job(None, 1, S(n_models=2, seeds="joint"))
    assert coerce(S, dict(n_models=2, seeds="consensus"))["seeds"] == "consensus"
    assert [c[0] for c in uimeta.TYPES["InitialModel"]["fields"]["seeds"]["choices"]] == ["independent", "consensus"]
    old = jobs.settings_of(SimpleNamespace(params=dict(n_models=2, seeds="joint", settings_version=5),
                                           type="InitialModel"), S)
    assert old.seeds == "joint" and old.n_models == 2


def test_seeds_joint_refused_by_the_engines():
    """A direct caller of the ab initio engines (sgd3d.run_particles, abinitio.run) with seeds joint is refused before
    any work, never run as the consensus route."""
    from celeris import abinitio as ab, sgd3d
    from celeris.jobs_initial import SEEDS_JOINT
    prm = ab.AbinitioParams(n_models=2, seeds="joint")
    for run in (lambda: sgd3d.run_particles(None, "", prm), lambda: ab.run(None, None, "", prm)):
        with pytest.raises(ValueError) as e:
            run()
        assert str(e.value) == SEEDS_JOINT


def test_ctf_refine_band_refused_at_make():
    """CtfRefine res_lo_a not coarser than res_hi_a left an empty fit band, refused only after the data had loaded."""
    from celeris.ctfrefine import CtfRefineSettings, ctf_refine_job
    with pytest.raises(ValueError, match="res_lo_a"):
        ctf_refine_job(None, 1, CtfRefineSettings(res_lo_a=3.0, res_hi_a=4.0))


def test_sharpen_fit_range_refused_at_make():
    """Sharpen fit_to_a coarser than fit_from_a was refused only after the masks were made: now when the job is made."""
    from celeris.sharpen import SharpenSettings, sharpen_job
    with pytest.raises(ValueError, match="fit_to_a"):
        sharpen_job(None, 1, SharpenSettings(fit_from_a=10.0, fit_to_a=12.0))


def test_density_modify_mask_input_follows_the_resolved_class(tmp_path):
    """DensityModify cls 0 on a job with classes takes the largest class's half maps (job_maps), but mask input read
    the job's plain mask.mrc (another class's, or none): it reads that class's classNN_mask.mrc now."""
    import numpy as np
    from celeris.denmod import DensityModifySettings, _mask_for
    from celeris.maputil import write_mrc
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Class3D", {}, [], "c")
    p.set_status(j, "finished", dict(classes=2))
    a, b = np.zeros((16, 16, 16), np.float32), np.zeros((16, 16, 16), np.float32)
    a[4:8], b[8:12] = 1, 1
    write_mrc(j.out("class01_mask.mrc"), a, 2.0)
    write_mrc(j.out("class02_mask.mrc"), b, 2.0)
    h = np.zeros((16, 16, 16), np.float32)
    m, src, _ = _mask_for(p, p.job(j.id), DensityModifySettings(mask="input"), h, h, 2.0, log=lambda *x: None, cls=2)
    assert src.endswith("class02_mask.mrc") and np.allclose(m, b)


def test_mask_segments_outside_the_split_refused():
    """MaskCreate segments with n_segments 0 (or a number above it) made an empty core without a warning."""
    from celeris.masking import MaskCreateSettings, mask_job
    for st in (MaskCreateSettings(segments=(1, 2), n_segments=0), MaskCreateSettings(segments=(13,), n_segments=12)):
        with pytest.raises(ValueError, match="n_segments"):
            mask_job(None, 1, None, st)


def test_class2d_combinations_refused_at_make():
    """Class2D filament_groups with helical off, membrane_psi_sigma_deg with helical on and init_hold_iter without
    init_refs were ignored in the run: refused when the job is made."""
    S = jobs.Class2DSettings
    for st, word in ((S(filament_groups=3, helical="off"), "filament_groups"),
                     (S(membrane_psi_sigma_deg=10.0, helical="on"), "membrane_psi_sigma_deg"),
                     (S(init_hold_iter=5), "init_refs")):
        with pytest.raises(ValueError, match=word):
            jobs.class2d_job(None, 1, st)
    jobs.class2d_combinations(S(filament_groups=3))                  # helical auto: decided from the particles


def test_pick_membrane_combinations_refused_at_make():
    """Pick membrane with filaments (switched off in the run) and membrane along with templates (along replaces the
    template picking) were accepted and ignored: refused when the job is made."""
    from celeris import pipeline as pl
    with pytest.raises(ValueError, match="not for filaments"):
        pl.pick_job(None, None, pl.PickSettings(membrane="avoid", filament_width_a=80.0))
    with pytest.raises(ValueError, match="clear templates"):
        pl.pick_job(None, None, pl.PickSettings(membrane="along", diameter_a=100.0, templates="12"))


def test_more_late_refusals_at_make():
    """HelicalIndex point_group (refused after the spectra), AmyloidInitialModel crossover_a with twist_deg (twist won
    silently), ParticleSets n_sets with split optics_group (ignored: one subset per group)."""
    from celeris import amyloid2d, helindexjob, particlesets
    with pytest.raises(ValueError, match="point group"):
        helindexjob.helical_index_job(None, None, 1, helindexjob.HelicalIndexSettings(point_group="X7"))
    with pytest.raises(ValueError, match="crossover_a and twist_deg"):
        amyloid2d.amyloid_job(None, 1, None, amyloid2d.AmyloidInitialModelSettings(crossover_a=700.0, twist_deg=-1.2))
    with pytest.raises(ValueError, match="optics_group"):
        particlesets._check(particlesets.ParticleSetsSettings(particles=(1,), split="optics_group", n_sets=3))
    particlesets._check(particlesets.ParticleSetsSettings(particles=(1,), split="optics_group"))


def test_regulariser_sampling_is_refused_and_old_jobs_run_fixed():
    """regulariser "sampling" (a Wiener term measured from both halves' voxels, reaching the references) was removed:
    refused when made, with or without wiener; a job that stored it reads "fixed" and its summary says so
    (jobspec.RETIRED_VALUES); the engines refuse it too."""
    from celeris import jobspec, reconstruct
    for w in (0.0, 1.0):
        with pytest.raises(ValueError, match="regulariser"):
            jobs.check_refine3d(jobs.Refine3DSettings(regulariser="sampling", wiener=w))
    jobs.check_refine3d(jobs.Refine3DSettings(regulariser="fixed"))

    class Old:
        params = dict(regulariser="sampling", settings_version=jobspec.version_of(jobs.Refine3DSettings))
    assert jobspec.settings_of(Old, jobs.Refine3DSettings).regulariser == "fixed"
    assert "removed" in jobspec.retired_note(Old)
    Old.params = dict(regulariser="fixed")
    assert jobspec.retired_note(Old) is None
    with pytest.raises(ValueError, match="regulariser"):
        reconstruct.solve_halves([], regulariser="sampling")


def test_tomo_import_star_takes_its_own_optics():
    """TomoImport from a RELION star applied only apix and tilt_axis_deg from the form: kv / cs_mm / amp_contrast /
    hand / dose_per_tilt given there were ignored - refused (uimeta.WHEN: star empty), and hidden on the form."""
    from celeris import jobspec
    from celeris.tomo_io import TomoImportSettings
    assert "star" in jobspec.when_refusal("TomoImport", TomoImportSettings(star="ts.star", kv=200.0))
    assert jobspec.when_refusal("TomoImport", TomoImportSettings(mdoc="m/", kv=200.0)) is None
    assert jobspec.when_refusal("TomoImport", TomoImportSettings(star="ts.star", apix=1.1)) is None


def test_filament_pick_threshold_without_traces_refused():
    """FilamentPick threshold without a traces input was stored and did nothing."""
    from celeris import filamentpick
    with pytest.raises(ValueError, match="traces"):
        filamentpick.filamentpick_job(None, 1, None, filamentpick.FilamentPickSettings(threshold=0.4))


def test_copies_and_edits(tmp_path):
    """Copies and edits, each on the real path:
    - Refine3D mask_tighten with mask "dynamic" (solvent_mask_arg's spelling of auto) is taken, not reset;
    - an edit writes the settings in place (the same number, audit job.settings_changed with its diff), judged by
      coerce, WHEN and the type's own settings checks; a value of another mode goes back to its default; a job
      reference the new mode does not read is refused with what to clear;
    - a rerun of a job whose settings are refused now is refused;
    - copies reset settings a job type does not support (TomoPolish scratch off) instead of refusing them."""
    from celeris import jobspec, scheduler
    from celeris.project import Project
    from celeris.tomo_ctfrefine import TomoPolishSettings
    assert jobspec.when_refusal("Refine3D", jobs.Refine3DSettings(mask="dynamic", mask_tighten="edges")) is None
    kept = jobspec.when_reset("Refine3D", jobs.Refine3DSettings, dict(mask="dynamic", mask_tighten="edges"))
    assert kept["mask_tighten"] == "edges"
    assert jobspec.when_reset("TomoPolish", TomoPolishSettings, dict(scratch="off"))["scratch"] == "auto"
    p = Project(str(tmp_path / "prj"))
    ex = p.new_job("Extract", {}, [], "ex")
    p.set_status(ex, "finished", dict(particles=100))
    c2 = p.new_job("Class2D", dict(jobspec.params_of(jobs.Class2DSettings(init_hold_iter=5)), particles=ex.id), [ex],
                   "c2")                                        # (settings no form makes)
    p.set_status(c2, "finished", {})
    with pytest.raises(ValueError, match="init_refs"):
        jobs.rerun(p, c2.id)
    with pytest.raises(ValueError, match="init_refs"):
        jobs.new_job(p, "Class2D", {"particles": ex.id}, dict(init_hold_iter=5))
    from celeris.tomojobs import new_job as tomo_new
    tr = p.new_job("TomoReconstruct", {}, [], "tr")
    p.set_status(tr, "finished", {})
    seg = p.new_job("MembraneSegment", {}, [], "seg")
    p.set_status(seg, "finished", {})
    tp = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id}, dict(mode="blob", diameter_a=200.0))
    n = scheduler.change_settings(p, tp.id, {"threshold": 0.5})          # (in place: the same number)
    assert n.id == tp.id and p.job(n.id).params["threshold"] == 0.5
    from celeris import audit
    ev = audit.entries(p, job=tp.id, action="job.settings_changed")
    assert ev and "threshold" in str(ev[-1])
    tq = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id},
                             dict(mode="membrane", surfaces=str(seg.id), diameter_a=200.0))
    with pytest.raises(ValueError, match="clear it"):                    # (the surfaces do nothing in blob)
        scheduler.change_settings(p, tq.id, {"mode": "blob"})
    n = scheduler.change_settings(p, tq.id, {"mode": "blob", "surfaces": ""})
    assert p.job(n.id).params["mode"] == "blob"
    pos = p.new_job("TomoPick", dict(mode="blob", diameter_a=200.0), [tr], "pos")
    p.set_status(pos, "finished", {})
    tl = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id},
                             dict(mode="learned", steps=500, diameter_a=200.0, positives=str(pos.id)))
    n = scheduler.change_settings(p, tl.id, {"mode": "blob", "positives": ""})   # (steps: back to its default)
    assert p.job(n.id).params["mode"] == "blob" and p.job(n.id).params["steps"] == 1500
    with pytest.raises(ValueError, match="steps"):
        scheduler.change_settings(p, n.id, {"steps": 700})
    r3 = p.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()), [], "r3")
    p.set_status(r3, "queued", {})
    with pytest.raises(ValueError, match="noise_model"):
        scheduler.change_settings(p, r3.id, {"noise_model": "resid"})

def test_imported_negative_scores_still_judged(tmp_path):
    """Only an imported score of exactly +0 is missing: a real negative score (CTFFIND's cross-correlation can be, -0.0
    a small one rounded) is still below min_ctf_score."""
    import numpy as np
    from celeris.curate import judge, limits, CurateSettings, micrograph_table
    from celeris import preprocess as pp
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    movies = []
    for i in range(3):
        f = tmp_path / "raw" / f"m{i}.mrc"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"\0" * 64)
        movies.append(str(f))
    imp = p.import_movies(movies)
    mc = p.new_job("MotionCtf", {"given_ctf": "given.json", "apix": 1.0}, [imp], "mc")
    for k, (mid, sc) in enumerate(zip(p.movies()["id"], (-0.1, 0.0, -0.0))):
        p.add_micrograph(mc, int(mid), str(tmp_path / f"m{k}.mrc"), 1.0, (64, 64),
                         pp.CTFFit(15000, 15000, 0.0, 4.0, sc, {}), meta=dict(ctf_score=sc))
    df = micrograph_table(p, mc)
    assert np.isnan(df["ctf_score"][1]) and df["ctf_score"][0] == -0.1 and not np.isnan(df["ctf_score"][2])
    ok, _ = judge(df, limits(CurateSettings(min_ctf_score=0.05), df))
    assert list(ok) == [False, True, False]


def test_reused_network_training_settings_refused():
    """Denoise and FilamentNet with a reused network train nothing: their training settings did nothing there."""
    from celeris import jobspec
    from celeris.denoise import DenoiseSettings
    from celeris.filamentnet import FilamentNetSettings
    assert "network" in jobspec.when_refusal("Denoise", DenoiseSettings(network=5, steps=4000))
    assert jobspec.when_refusal("Denoise", DenoiseSettings(steps=4000)) is None
    assert "network" in jobspec.when_refusal("FilamentNet", FilamentNetSettings(network=5, train_micrographs=10))
    assert jobspec.when_refusal("FilamentNet", FilamentNetSettings(network=5, threshold=0.5)) is None


def test_3d_tomo_jobs_refuse_stacks_without_premultiplied_ctf(tmp_path):
    """TomoExtract premultiply_ctf off makes stacks every 3D tomography job refused only when it ran (TomoSet.load):
    the input chooser / make refuses them now; with it on they are taken."""
    from celeris import jobinputs
    from celeris.project import Project
    from celeris.tomojobs import tomo_registry
    p = Project(str(tmp_path / "prj"))
    off = p.new_job("TomoExtract", dict(premultiply_ctf=False), [], "off")
    on = p.new_job("TomoExtract", dict(premultiply_ctf=True), [], "on")
    spec = tomo_registry()["TomoRefine3D"]
    i = next(x for x in spec.inputs if x.name == "stacks")
    assert "premultiply_ctf" in jobinputs._premultiply_refusal(p, "TomoRefine3D", i, p.job(off.id))
    assert jobinputs._premultiply_refusal(p, "TomoRefine3D", i, p.job(on.id)) is None
    from celeris import tomojobs                     # (tomojobs.new_job: the same input rule)
    with pytest.raises(ValueError, match="premultiply_ctf"):
        tomojobs.new_job(p, "TomoRefine3D", {"stacks": off.id}, {})


def test_tomo_refine3d_combinations():
    """TomoRefine3D: local motion settings without local_radius_a, a lattice / cylinder helical start with a reference
    (both ignored in the run) are refused when made; the global search stays within max_offset_a (it could move an
    origin past it, leaving every later local candidate at -inf and argmax on the first)."""
    from celeris import tomo_refine as tr
    S = tr.TomoRefine3DSettings
    with pytest.raises(ValueError, match="local_radius_a"):
        tr.check_combinations(S(local_motion="bayesian"))
    tr.check_combinations(S(local_motion="bayesian", local_radius_a=400.0))
    with pytest.raises(ValueError, match="helical_start lattice"):
        tr.check_combinations(S(helical_start="lattice"), reference=7)
    tr.check_combinations(S(helical_start="lattice"))
    assert tr.global_limit_a(30.0, 10.0) == 10.0 and tr.global_limit_a(30.0, 0.0) == 30.0


def test_refuse_is_bound_before_any_call():
    """Every function that calls jobspec.refuse imports it at its own top level before the first call (an import inside
    one branch leaves it unbound on the other: an UnboundLocalError instead of the refusal)."""
    import ast
    import glob
    import os
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")
    bad = []
    for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        tr = ast.parse(open(f, encoding="utf-8").read())
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "refuse" for a in n.names) for n in tr.body):
            continue
        for fn in ast.walk(tr):
            if not isinstance(fn, ast.FunctionDef) or "refuse" in {a.arg for a in fn.args.args}:
                continue
            calls = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == "refuse"]
            top = [n.lineno for n in fn.body if isinstance(n, ast.ImportFrom) and any(a.name == "refuse" for a in n.names)]
            if calls and (not top or min(top) > min(calls)):
                bad.append(f"{os.path.relpath(f, root)}:{fn.lineno} {fn.name}")
    assert not bad, bad


def test_empty_is_auto_and_accepted_spellings_coerce():
    """"" is the auto value where the readers read it so: a WHEN gate on mask "" is the automatic mask's; a
    fixed choice "" is its default. TomoRefine3D n_local 0 (the identity grid) is valid."""
    from celeris import jobspec
    assert jobspec.when_refusal("Refine3D", jobs.Refine3DSettings(mask="", mask_tighten="auto")) is None
    assert "mask_tighten" in jobspec.when_refusal("Refine3D", jobs.Refine3DSettings(mask="12", mask_tighten="auto"))
    assert jobspec.when_reset("Refine3D", jobs.Refine3DSettings, dict(mask="", mask_tighten="auto"))["mask_tighten"] == "auto"
    assert jobspec.coerce(jobs.Class2DSettings, {"hard_pose": ""}) == {"hard_pose": "auto"}
    assert jobspec.coerce(jobs.registry()["TomoRefine3D"].settings, {"n_local": 0}) == {"n_local": 0}


def test_review_final_round(tmp_path):
    """An imported score is stored unrounded (0.00004 is a score, not the missing 0);
    MapScore quantile 1 and keep_fpr 0 are valid; RefineChain refuses a band that is empty once its unset end follows
    the start; TomoMotionCtf flip_y "" / " " is no flip in coerce, as the reader reads it; settings naming a job by
    number (TomoPick network) are never reset or judged by WHEN; refusal texts say what to change."""
    import numpy as np
    from celeris import curate, jobspec, refinechain as rc
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.tomojobs import tomo_registry
    fit = pp.CTFFit(15000, 15000, 0.0, 4.0, 0.00004, {})
    mic = type("Mic", (), dict(sum=np.zeros((8, 8), np.float32), apix=1.0, regions=None, exposure=None))()
    sc = pl._ctf_stats(fit, mic)["ctf_score"]
    assert sc == 0.00004
    mc = type("J", (), dict(params=dict(given_ctf="g.json")))()
    assert curate._scores(np.array([sc, 0.0]), mc)[0] == sc and np.isnan(curate._scores(np.array([sc, 0.0]), mc)[1])
    ms = jobs.registry()["MapScore"].settings
    assert jobspec.coerce(ms, dict(quantile=1.0, keep_fpr=0.0)) == dict(quantile=1.0, keep_fpr=0.0)
    with pytest.raises(ValueError, match="empty"):
        rc.band_of(rc.RefineChainSettings(band_lo_a=3.0), 4.0)
    assert rc.band_of(rc.RefineChainSettings(band_lo_a=3.0), None) == (3.0, 0.0)
    assert rc.band_of(rc.RefineChainSettings(), 4.0) == (5.4, 4.0)
    tm = tomo_registry()["TomoMotionCtf"].settings
    for v, want in (("", "no"), (" ", "no"), ("true", "yes"), ("auto", "auto")):
        assert jobspec.coerce(tm, {"flip_y": v}) == {"flip_y": want}
    tp = tomo_registry()["TomoPick"].settings
    out = jobspec.when_reset("TomoPick", tp, dict(mode="blob", network="12", steps=500))
    assert out["network"] == "12" and out["steps"] == 1500                  # (a reference: never reset ...)
    assert "clear it" in jobspec.when_refusal("TomoPick", tp(mode="blob", network="12"))     # (... but judged)
    assert "clear it" in jobspec.when_refusal("TomoPick", tp(mode="blob", positives="12"))
    assert jobspec.when_refusal("TomoPick", tp(mode="blob", network="0")) is None
    with pytest.raises(ValueError, match="helical on or auto"):
        jobs.class2d_combinations(jobs.Class2DSettings(filament_groups=3, helical="off"))
    with pytest.raises(ValueError, match="membrane_psi_sigma_deg 0"):
        jobs.class2d_combinations(jobs.Class2DSettings(membrane_psi_sigma_deg=5.0, helical="on"))


def test_edits_run_the_makers_checks_and_merge_before_reset(tmp_path):
    """An edit in place runs the make function's checks (Polish joint_rounds without warp was saved); an edit with new
    inputs merges the form's values first, then resets what the merged mode switches off (learned -> blob with steps
    500 was refused)."""
    from celeris import scheduler
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", {}, [], "r")
    p.set_status(rj, "finished", {})
    from celeris import polish
    from celeris.jobspec import params_of
    pj = p.new_job("Polish", dict(params_of(polish.PolishSettings()), refine=rj.id), [rj], "po")
    p.set_status(pj, "queued", {})
    with pytest.raises(ValueError, match="warp"):
        scheduler.change_settings(p, pj.id, dict(joint_rounds=2, warp=False))
    t1 = p.new_job("TomoReconstruct", {}, [], "t1")
    t2 = p.new_job("TomoReconstruct", {}, [], "t2")
    for t in (t1, t2):
        p.set_status(t, "finished", {})
    tp = p.new_job("TomoPick", dict(mode="learned", steps=500, diameter_a=200.0, tomograms=t1.id), [t1], "tp")
    p.set_status(tp, "queued", {})
    n = scheduler.edit_job(p, tp.id, inputs={"tomograms": t2.id}, settings={"mode": "blob"})
    assert p.job(n.id).params["mode"] == "blob" and p.job(n.id).params["steps"] == 1500


def test_edits_in_place_and_input_remakes(tmp_path):
    """A settings edit stays in place (the same number; a failed job restarted as itself) and runs
    only the settings' own checks (no make); an edit of the inputs (made again, _remake) repoints the settings naming
    the old job in free text (a TomoRefine3D mask "12") and keeps follow and the Live marks; a TomoRefine3D /
    TomoClass3D mask job named by number is an input (waited for), a number no job has refused; tomo_pick_job leaves
    the caller's settings as they were; the settings naming a job by number include FitModel / ModelFromSequence
    region, MultiBody body_masks and VolumeTools local_masks."""
    from celeris import jobinputs, scheduler, tomo_pick, tomo_refine
    from celeris.project import Project
    from celeris.tomojobs import tomo_registry
    p = Project(str(tmp_path / "prj"))
    tr = p.new_job("TomoReconstruct", {}, [], "tr")
    p.set_status(tr, "finished", {})
    tp = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id}, dict(mode="blob", diameter_a=200.0))
    p.set_status(p.job(tp.id), "failed", dict(error="x"))
    n = scheduler.change_settings(p, tp.id, {"threshold": 0.4})
    assert n.id == tp.id and n.status == "queued" and p.job(n.id).params["threshold"] == 0.4
    mk = p.new_job("MaskCreate", {}, [], "mk")                           # (queued: the refinement waits for it)
    p.set_status(mk, "queued", {})
    assert [m.id for m in tomo_refine.mask_input(p, str(mk.id))] == [mk.id]
    assert tomo_refine.mask_input(p, "auto") == [] and tomo_refine.mask_input(p, "/x/m.mrc") == []
    with pytest.raises(ValueError, match="no job 999"):
        tomo_refine.mask_input(p, "999")
    s = tomo_registry()["TomoPick"].settings(mode="blob", diameter_a=200.0, tomogram="raw")
    try:
        tomo_pick.tomo_pick_job(p, tr.id, s)
    except ValueError:
        pass
    assert s.tomogram == "raw"
    for t, k in (("FitModel", "region"), ("ModelFromSequence", "region"), ("MultiBody", "body_masks"),
                 ("VolumeTools", "local_masks"), ("TomoPick", "network")):
        assert k in jobinputs.reference_keys(t), (t, k)
    from celeris.scheduler import _repoint_plan, _repoint_words
    assert _repoint_words("12", 12, 30) == "30" and _repoint_words("5, 12:2", 12, 30) == "5, 30:2"
    assert _repoint_words("/x/12.mrc", 12, 30) == "/x/12.mrc" and _repoint_words("112", 12, 30) == "112"
    m2 = p.new_job("MaskCreate", {}, [], "m2")
    p.set_status(m2, "queued", {})
    rf = p.new_job("TomoRefine3D", dict(mask=str(mk.id)), [mk], "rf")
    p.set_status(rf, "queued", {})
    jid, ins, params = _repoint_plan(p, p.job(rf.id), mk.id, m2.id)
    assert params["mask"] == str(m2.id) and m2.id in ins
    assert "follow" in scheduler.REMAKE_KEEPS and "live" in scheduler.REMAKE_KEEPS



def test_settings_edit_runs_the_settings_checks_in_place(tmp_path):
    """An edit in place runs the make functions' refusals that read only the settings (no make): Polish joint_rounds
    without warp, a Pick membrane mode with filaments."""
    from celeris import polish, scheduler
    from celeris import pipeline as pl
    from celeris.jobspec import params_of
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", {}, [], "r")
    p.set_status(rj, "finished", {})
    pj = p.new_job("Polish", dict(params_of(polish.PolishSettings()), refine=rj.id), [rj], "po")
    p.set_status(pj, "queued", {})
    with pytest.raises(ValueError, match="warp"):
        scheduler.change_settings(p, pj.id, dict(joint_rounds=2, warp=False))
    with pytest.raises(ValueError, match="membrane avoid"):
        pl.check_pick(pl.PickSettings(membrane="avoid", filament_width_a=80.0))
    mc = p.new_job("MotionCtf", dict(params_of(pl.MotionSettings(apix=1.0))), [], "mc")
    pk = p.new_job("Pick", dict(params_of(pl.PickSettings(diameter_a=100.0)), micrographs=mc.id), [mc], "pk")
    p.set_status(pk, "queued", {})
    with pytest.raises(ValueError, match="membrane avoid"):
        scheduler.change_settings(p, pk.id, dict(membrane="avoid", filament_width_a=80.0))


def test_final_review_edits_and_input_remakes(tmp_path):
    """Through scheduler.change_settings / change_inputs:
    1. a reference cleared in place leaves the job's inputs (unless another setting still names it);
    2. a free-text reference (TomoPick positives) pointed at another job makes the queued job again with it, as a
       new input does (it was refused "names another job: make a new job for that");
    3. a mask-mode change (auto -> static, a path) is not a reference change;
    4. an input remake repoints str / list references (a Refine3D mask "12" or "012_name", init_refs) of the jobs
       queued on it;
    5. a Live job's inputs are not edited (its session names it);
    6. the settings-only checks of LocalRefine / Reconstruct / HeteroRefine / TomoRefine3D run on an edit;
    7. a remake moves the final mark and keeps workflow_key."""
    from celeris import scheduler
    from celeris.jobspec import params_of
    from celeris.project import Project
    from celeris.tomojobs import tomo_registry
    p = Project(str(tmp_path / "prj"))
    tr = p.new_job("TomoReconstruct", {}, [], "tr")
    seg = p.new_job("MembraneSegment", {}, [], "seg")
    for x in (tr, seg):
        p.set_status(x, "finished", {})
    tq = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id},
                             dict(mode="membrane", surfaces=str(seg.id), diameter_a=200.0))
    assert seg.id in p.job(tq.id).inputs
    scheduler.change_settings(p, tq.id, {"mode": "blob", "surfaces": ""})          # 1.
    assert seg.id not in p.job(tq.id).inputs and tr.id in p.job(tq.id).inputs and p.job(tq.id).params["mode"] == "blob"
    pos = p.new_job("TomoPick", dict(mode="blob", diameter_a=200.0), [tr], "pos")
    pos2 = p.new_job("TomoPick", dict(mode="blob", diameter_a=200.0), [tr], "pos2")
    for x in (pos, pos2):
        p.set_status(x, "finished", {})
    tl = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id},
                             dict(mode="learned", diameter_a=200.0, positives=str(pos.id)))
    n2 = scheduler.change_settings(p, tl.id, {"positives": str(pos2.id)})            # 2.
    assert n2.id != tl.id and n2.status == "queued" and n2.params["positives"] == str(pos2.id)
    assert pos2.id in n2.inputs and pos.id not in n2.inputs and p.job(tl.id).status == "deleted"
    r3 = p.new_job("Refine3D", params_of(jobs.Refine3DSettings()), [], "r3")
    p.set_status(r3, "queued", {})
    for m in ("static", "/data/m.mrc", "auto"):                                       # 3.
        scheduler.change_settings(p, r3.id, {"mask": m})
        assert p.job(r3.id).params["mask"] == m
    # 4. an input remake: the jobs queued on the old one, their str / list references repointed
    ex = p.new_job("Extract", {}, [], "ex")
    p.set_status(ex, "finished", dict(particles=100))
    mk = p.new_job("MaskCreate", {}, [r3], "mk")
    mk2 = p.new_job("MaskCreate", {}, [r3], "mk2")
    for x in (mk, mk2):
        p.set_status(x, "queued", {})
    from celeris.scheduler import _repoint_plan
    for val in (str(mk.id), p.job(mk.id).name):
        rf = p.new_job("Refine3D", dict(params_of(jobs.Refine3DSettings(mask=val))), [mk], "rf")
        p.set_status(rf, "queued", {})
        _, ins, params = _repoint_plan(p, p.job(rf.id), mk.id, mk2.id)
        assert params["mask"] == str(mk2.id) and mk2.id in ins
    c2 = p.new_job("Class2D", dict(params_of(jobs.Class2DSettings()), init_refs=f"{mk.id}:2"), [mk], "c2")
    _, _, params = _repoint_plan(p, p.job(c2.id), mk.id, mk2.id)
    assert params["init_refs"] == f"{mk2.id}:2"
    # 5. a Live job
    lv = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id}, dict(mode="blob", diameter_a=200.0))
    p.update_params(p.job(lv.id), live=True)
    with pytest.raises(ValueError, match="Live session"):
        scheduler.change_inputs(p, lv.id, {"tomograms": seg.id})
    # 6. settings-only checks in place
    lr = p.new_job("LocalRefine", params_of(jobs.registry()["LocalRefine"].settings()), [], "lr")
    rc = p.new_job("Reconstruct", params_of(jobs.registry()["Reconstruct"].settings()), [], "rc")
    hr = p.new_job("HeteroRefine", params_of(jobs.registry()["HeteroRefine"].settings()), [], "hr")
    t3 = p.new_job("TomoRefine3D", params_of(tomo_registry()["TomoRefine3D"].settings()), [], "t3")
    for x in (lr, rc, hr, t3):
        p.set_status(x, "queued", {})
    with pytest.raises(ValueError, match="regulariser"):
        scheduler.change_settings(p, lr.id, dict(regulariser="sampling", wiener=1.0))
    with pytest.raises(ValueError, match="soft_final"):
        scheduler.change_settings(p, rc.id, dict(soft_final=1, wiener=1.0))
    with pytest.raises(ValueError, match="global_search off"):
        scheduler.change_settings(p, hr.id, dict(global_search=False))
    with pytest.raises(ValueError, match="input poses are not used"):
        scheduler.change_settings(p, hr.id, dict(prior_deg=5.0))
    with pytest.raises(ValueError, match="rescue_iters"):           # (no longer a HeteroRefine setting)
        scheduler.change_settings(p, hr.id, dict(rescue_iters=[2]))
    with pytest.raises(ValueError, match="half_start"):
        scheduler.change_settings(p, t3.id, dict(half_start=True))
    # 7. the final mark and workflow_key follow an input remake
    assert "workflow_key" in scheduler.REMAKE_KEEPS and "mark_final" not in scheduler.REMAKE_KEEPS
    a = scheduler.queue_job(p, "TomoPick", {"tomograms": tr.id}, dict(mode="blob", diameter_a=200.0))
    p.update_params(p.job(a.id), workflow_key="pick")
    p.mark_final(a, note="n")
    tr2 = p.new_job("TomoReconstruct", {}, [], "tr2")
    p.set_status(tr2, "finished", {})
    n = scheduler.change_inputs(p, a.id, {"tomograms": tr2.id})
    assert n.id != a.id and p.job(n.id).params.get("workflow_key") == "pick"
    assert n.id in p.final_marks() and a.id not in p.final_marks()


def test_edit_new_inputs_with_a_mask_taken_out(tmp_path):
    """Change settings or inputs… of a failed VolumeTools job: a new map input and the mask (a path to another job's
    mask file) taken out in the same edit is made again with no mask - it was refused "mask names another job" though
    the form named none. A mask naming another job by number is checked as at make: a job that holds no mask is
    refused in make's words, one that holds a mask is taken."""
    import os
    import torch
    from celeris import abinitio as ab
    from celeris import scheduler
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))

    def map_job(label):
        j = p.new_job("Refine3D", dict(particles=0, sym="C1"), [], label)
        ab._save_mrc(j.out("map_nomask.mrc"), torch.zeros(16, 16, 16), 2.0)
        ab._save_mrc(j.out("mask.mrc"), torch.ones(16, 16, 16), 2.0)
        p.set_status(j, "finished", dict(resolution_a=8.0, sym="C1"))
        return p.job(j.id)
    a, b = map_job("a"), map_job("b")
    path = os.path.relpath(a.find("mask.mrc"), p.root)
    vt = jobs.new_job(p, "VolumeTools", {"map": a.id}, dict(operation="shift", shift_z=-10.0, mask=path))
    p.set_status(vt, "failed", {})
    mk = p.new_job("MaskCreate", {}, [a], "mk")
    p.set_status(mk, "finished", {})
    ex = p.new_job("Extract", {}, [], "ex")
    p.set_status(ex, "finished", {})
    with pytest.raises(ValueError, match="holds no mask"):
        scheduler.edit_job(p, vt.id, inputs={"map": b.id}, settings=dict(mask=str(ex.id)))
    assert p.job(vt.id).status == "failed" and p.job(vt.id).params["map"] == a.id
    n = scheduler.edit_job(p, vt.id, inputs={"map": b.id}, settings=dict(mask="", shift_z=-115.0))
    assert n.params["map"] == b.id and not n.params.get("mask") and n.params["shift_z"] == -115.0
    p.set_status(n, "failed", {})
    n = scheduler.edit_job(p, n.id, inputs={"map": a.id}, settings=dict(mask=str(mk.id)))
    assert n.params["map"] == a.id and n.params["mask"] == str(mk.id)
