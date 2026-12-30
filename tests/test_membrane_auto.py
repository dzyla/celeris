# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refine3D membrane "auto" (jobs.membrane_args, localreg.half_evidence): on phantoms the evidence - the share of the
solvent mask whose density has no signal at the current resolution - is above the decision threshold for an ordered
core inside a disordered belt (a micelle) and below it for an ordered particle; the setting's modes and the rule that
a value the user set wins. CPU, small box (~10 s).

    CELERIS_DEVICE=cpu pytest -q tests/test_membrane_auto.py
"""
import pytest
import torch

from celeris import abinitio as ab, jobs, localreg as lr
from celeris.abinitio import corrected_masked_fsc

N, APIX, RES = 64, 1.0, 3.0


def _lp(x, res):
    kk = lr._kk(N, x.device)
    return torch.fft.irfftn(torch.fft.rfftn(x) * torch.exp(-2 * (kk / (N * APIX / res)) ** 2), s=x.shape)


def _halves(belt: bool, seed: int):
    """An ordered core (detail to 3 A) of radius 10 px; with belt, a shell 10-18 px with detail only to 12 A (a micelle:
    density, no high-resolution signal). Two halves with independent noise; mask = the particle."""
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(N).float() - N // 2
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    soft = lambda m: _lp(m.float(), 4.0).clamp(0, 1)                     # noqa: E731
    outer = 18 if belt else 14
    core = soft(rr < (10 if belt else outer))
    sig = 3 * core * _lp(torch.randn(N, N, N, generator=g), 3.0)
    if belt:
        sig = sig + 3 * soft((rr >= 10) & (rr < outer)) * _lp(torch.randn(N, N, N, generator=g), 12.0)
    mask = soft(rr < outer + 2)
    h1, h2 = (sig + _lp(torch.randn(N, N, N, generator=g), 2.2) for _ in range(2))
    return h1, h2, mask


@pytest.mark.parametrize("seed", [1, 2])
def test_evidence_separates_a_belt_from_an_ordered_particle(seed):
    out = {}
    for belt in (False, True):
        h1, h2, mask = _halves(belt, seed)
        fsc = corrected_masked_fsc(h1, h2, mask)
        out[belt] = [lr.half_evidence(h, APIX, RES, mask, fsc) for h in (h1, h2)]     # each half alone
    key, thr = jobs.MEMBRANE_KEY, jobs.MEMBRANE_THRESHOLD
    assert all(ev[key] >= thr + 10 for ev in out[True]), out
    assert all(ev[key] <= thr - 10 for ev in out[False]), out


def _settings(**kw):
    s = jobs.Refine3DSettings()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def _core(s):
    from celeris.refinecore import engine_args
    return {k: v for k, v in engine_args(s, log=lambda *a: None).items()
            if k in ("local_reg", "local_reg_opts", "align_factor")}


@pytest.fixture(autouse=True)
def clean_membrane_env(monkeypatch):
    for key in ("CHECK", "PROBE", "SETTLE", "SETTLE_MASK"):
        monkeypatch.delenv("CELERIS_MEMBRANE_" + key, raising=False)


@pytest.mark.parametrize("settings", [
    {}, dict(membrane_mask_band=2.0), dict(local_reg_mask_floor=0.3), dict(align_res_factor=1.5),
    dict(local_reg_mask_floor=0.3, align_res_factor=1.5), dict(local_reg=False, membrane_mask_band=2.0),
    dict(membrane="on"), dict(membrane="off"), dict(helical=True), dict(probe=True),
])
def test_obsolete_switch_does_not_change_membrane_settings(monkeypatch, settings):
    options = settings.copy()
    helical = options.pop("helical", False)
    if options.pop("probe", False):
        monkeypatch.setenv("CELERIS_MEMBRANE_PROBE", "1")
    s = _settings(**options)

    def configured():
        core = _core(s)
        auto, record = jobs.membrane_args(s, core, helical=helical)
        return auto, record, core

    default = configured()
    for value in ("0", "1"):
        monkeypatch.setenv("CELERIS_MEMBRANE_CHECK", value)
        assert configured() == default


@pytest.mark.parametrize("key", ["check", "mask_check"])
def test_stale_membrane_options_rejected_before_coarse_sampling(key):
    with pytest.raises(ValueError, match=rf"membrane_auto.*{key}"):
        ab.refine_particles(None, None, None, None, None, membrane_auto={key: True}, coarse_sample=1)


@pytest.mark.parametrize("key", ["local_reg", "noise_model"])
def test_auto_never_applies_a_setting_both_halves_share(key):
    """Each half applies its own decision, so auto may switch only what acts on that half alone (its graded mask, its
    band); the local regularisation's switch acts on both."""
    with pytest.raises(ValueError, match=rf"per half.*{key}"):
        ab.refine_particles(None, None, None, None, None, membrane_auto={"apply": {"mask_floor": 0.6, key: 2.0}},
                            coarse_sample=1)
    ab._check_membrane_auto({"apply": {"mask_floor": 0.6, "mask_band": 2.0, "align_factor": 2.0}})   # (per half)


def test_each_half_takes_the_band_of_its_own_decision():
    """membrane_auto's align_factor goes to the halves that detected; the other keeps its own band (and the band of
    each half is the alignment band of that half's own factor)."""
    mem = dict(apply=dict(mask_floor=0.6, align_factor=2.0), detected_halves=[False, True])
    assert ab._membrane_band([1.0, 1.0], mem) == [1.0, 2.0]
    assert ab._membrane_band([1.5, 1.5], dict(mem, detected_halves=[True, False])) == [2.0, 1.5]
    assert ab._membrane_band([1.0, 1.0], dict(apply=dict(mask_floor=0.6), detected_halves=[True, True])) == [1.0, 1.0]
    k1, k2 = ab._band_halves([1.0, 2.0], 200.0, 20.0, 64)
    assert k1 == ab.align_shell(200.0, 20.0, 64) and k2 == 1.15 * 2.0 * 200.0 / 20.0 + 3 and k2 > k1
    assert ab._band_halves([2.0, 2.0], 200.0, 20.0, 64) == [k2, k2]


def test_modes_and_user_values_win():
    s = _settings()                                           # the default: auto
    assert s.membrane == "auto"
    c = _core(s)
    auto, rec = jobs.membrane_args(s, c)
    assert rec["mode"] == "auto"
    # auto applies per half: each half that detects takes the graded mask and the wider band for itself
    assert auto == dict(at_a=6.0, threshold=20.0, key="low_signal_pct", apply=dict(mask_floor=0.6, align_factor=2.0))
    assert c["local_reg"] and c.get("align_factor", 1.0) == 1.0       # local_reg: Refine3D's default
    # on: the settings at once, nothing measured
    s = _settings(membrane="on")
    c = _core(s)
    auto, rec = jobs.membrane_args(s, c)
    assert auto is None and c["local_reg"] and c["local_reg_opts"]["mask_floor"] == jobs.MEMBRANE_APPLY["mask_floor"]
    assert c["align_factor"] == jobs.MEMBRANE_APPLY["align_factor"]
    # off: nothing
    s = _settings(membrane="off")
    c = _core(s)
    c0 = dict(c)
    assert jobs.membrane_args(s, c)[0] is None and c == c0
    # a value the user set wins: align 1.5 and floor 0.3 are kept
    s = _settings(membrane="on", align_res_factor=1.5, local_reg_mask_floor=0.3)
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["align_factor"] == 1.5 and c["local_reg_opts"]["mask_floor"] == 0.3
    # all of them set already (the Membrane or flexible preset): auto has nothing to decide
    s = _settings(local_reg=True, align_res_factor=2.0, local_reg_mask_floor=0.6)
    auto, rec = jobs.membrane_args(s, _core(s))
    assert auto is None and "already" in rec["why"]
    # helical: never
    assert jobs.membrane_args(_settings(membrane="on"), _core(_settings()), helical=True)[0] is None
    with pytest.raises(ValueError):
        jobs.membrane_args(_settings(membrane="maybe"), _core(_settings()))


def test_summary_floor_with_a_floor_the_user_set_and_one_half_detecting():
    """local_reg_mask_floor set in the job: auto applies only the band; with one half detecting the summary keeps the
    job's floor (no per-half floor, no KeyError)."""
    from celeris.jobs_refine3d import local_reg_used
    s = _settings(local_reg_mask_floor=0.3)
    auto, rec = jobs.membrane_args(s, _core(s))
    assert auto["apply"] == dict(align_factor=2.0)
    rec = dict(rec, detected=True, detected_halves=[False, True], applied=dict(auto["apply"]))
    assert local_reg_used(s, rec)["mask_floor"] == 0.3
    s = _settings()
    rec = dict(detected=True, detected_halves=[False, True], applied=dict(mask_floor=0.6, align_factor=2.0))
    assert local_reg_used(s, rec)["mask_floor"] == [1.0, 0.6]


def test_mask_band_goes_with_the_floor_only():
    from celeris.jobs_refine3d import Refine3DSettings
    assert Refine3DSettings().membrane_mask_band == 0.0                          # off: data-dependent
    auto, _ = jobs.membrane_args(_settings(), _core(_settings()))
    assert "mask_band" not in auto["apply"]
    auto, _ = jobs.membrane_args(_settings(membrane_mask_band=2.0), _core(_settings()))
    assert auto["apply"]["mask_band"] == 2.0
    s = _settings(membrane="on", membrane_mask_band=2.0)
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["local_reg_opts"]["mask_band"] == 2.0
    s = _settings(membrane="on", local_reg_mask_floor=0.3, membrane_mask_band=2.0)   # the user's own floor: no band
    c = _core(s)
    jobs.membrane_args(s, c)
    assert c["local_reg_opts"]["mask_floor"] == 0.3 and "mask_band" not in c["local_reg_opts"]
    s = _settings(membrane="on", local_reg=False, membrane_mask_band=2.0)    # no graded reference: not applied
    c = _core(s)
    _, rec = jobs.membrane_args(s, c)
    assert "mask_band" not in rec["applied"] and "local_reg off" in rec["mask_band_unused"]
    assert "mask_band" not in (c.get("local_reg_opts") or {})
    s = _settings(local_reg=False, membrane_mask_band=2.0)                    # auto: the band alone
    auto, rec = jobs.membrane_args(s, _core(s))
    assert auto["apply"] == dict(align_factor=2.0) and "mask_band_unused" in rec and "mask_floor_unused" in rec
    s = _settings(local_reg=False, align_res_factor=1.5)                      # ... set by the user: nothing to apply
    auto, rec = jobs.membrane_args(s, _core(s))
    assert auto is None and "local_reg off" in rec["why"]


def test_mask_band_only_with_membrane_on_or_auto():
    from celeris.jobspec import when_refusal, when_reset
    from celeris.jobs_refine3d import Refine3DSettings
    assert when_refusal("Refine3D", _settings(membrane_mask_band=2.0)) is None
    assert when_refusal("Refine3D", _settings(membrane="on", membrane_mask_band=2.0)) is None
    assert "membrane_mask_band" in when_refusal("Refine3D", _settings(membrane="off", membrane_mask_band=2.0))
    v = when_reset("Refine3D", Refine3DSettings, dict(membrane="off", membrane_mask_band=2.0))   # (workflow capture,
    assert v["membrane_mask_band"] == 0.0                                                     # a Live copy)


def test_graded_reference_keeps_the_low_frequencies():
    from celeris.abinitio import graded_reference
    g = torch.Generator().manual_seed(0)
    n, apix = 48, 2.0
    x = torch.randn(n, n, n, generator=g)
    z = torch.arange(n, dtype=torch.float32) - n / 2
    r = (z[:, None, None] ** 2 + z[None, :, None] ** 2 + z[None, None, :] ** 2).sqrt()
    mask = (r < 18).float()
    w = torch.where(z[None, None, :] > 0, torch.tensor(0.6), torch.tensor(1.0)).expand(n, n, n)
    ref0, gm0 = graded_reference(x, mask, w, apix, 0.0)          # band 0: the graded mask as it was
    assert torch.equal(ref0, x * mask * w) and torch.equal(gm0, mask * w)
    ref, gm = graded_reference(x, mask, w, apix, 16.0)            # the removed part back below ~1 / 16 A (roll-off)
    assert torch.equal(gm, mask * w)
    k = torch.sqrt(torch.fft.fftfreq(n, apix)[:, None, None] ** 2 + torch.fft.fftfreq(n, apix)[None, :, None] ** 2
                   + torch.fft.rfftfreq(n, apix)[None, None, :] ** 2)
    F, F0, Fm = (torch.fft.rfftn(v) for v in (ref, ref0, x * mask))
    lo, hi = k < 1 / 48.0, k > 1 / 6.0
    # low frequencies: as masked without the weight; high: as the graded mask
    e_lo = ((F - Fm).abs()[lo].norm() / Fm.abs()[lo].norm()).item()
    e0_lo = ((F0 - Fm).abs()[lo].norm() / Fm.abs()[lo].norm()).item()
    assert e_lo < 0.25 * e0_lo
    assert ((F - F0).abs()[hi].norm() / F0.abs()[hi].norm()).item() < 1e-3


class _Half:
    def __init__(self, x):
        self.x = x

    def real(self):
        return self.x


def test_engine_decides_once_and_records_why():
    from celeris.abinitio import _membrane_decide
    for belt in (True, False):
        h1, h2, mask = _halves(belt, 3)
        fsc = corrected_masked_fsc(h1, h2, mask)
        mem = dict(at_a=jobs.MEMBRANE_AT_A, key=jobs.MEMBRANE_KEY, threshold=jobs.MEMBRANE_THRESHOLD,
                   apply=dict(jobs.MEMBRANE_APPLY), pending=True, trace=[])
        lines = []
        _membrane_decide(mem, (_Half(h1), _Half(h2)), mask, fsc, RES, N * APIX, N, N / 2 / 1.15, 0.0, 4, lines.append)
        assert mem["pending"] is False and mem["detected"] is belt and mem["iteration"] == 5
        assert mem["detected_halves"] == [belt, belt] and len(mem["evidence"]) == 2      # each half's own
        assert "half 1:" in mem["why"] and "half 2:" in mem["why"] and len(lines) == 1
        _membrane_decide(mem, (_Half(h1), _Half(h2)), mask, fsc, RES, N * APIX, N, N / 2 / 1.15, 0.0, 5, lines.append)
        assert mem["iteration"] == 5 and len(lines) == 1          # decided once: a second call changes nothing


def test_each_half_decides_from_its_own_map(monkeypatch):
    """One half above the threshold and one below: each half's decision is its own value's, and each half's graded
    mask (floor, roll-off) is its own - the other keeps the run's own settings whatever this half decided. (Each half's
    evidence from its own map alone: test_evidence_separates_a_belt_from_an_ordered_particle.)"""
    from celeris.abinitio import _membrane_decide, _membrane_floors
    mask = torch.ones(5)
    a, b = torch.zeros(5), torch.ones(5)
    monkeypatch.setattr(lr, "half_evidence", lambda x, *_, **__: dict(low_signal_pct=30.0 if x is a else 10.0))
    for halves, want in (((a, b), [True, False]), ((b, a), [False, True])):
        mem = dict(key=jobs.MEMBRANE_KEY, threshold=jobs.MEMBRANE_THRESHOLD,
                   apply=dict(mask_floor=0.6, mask_band=2.0), pending=True, trace=[])
        _membrane_decide(mem, tuple(_Half(h) for h in halves), mask, None, RES, N * APIX, N, 1, 0.0, 4, lambda *_: None)
        assert mem["detected_halves"] == want and mem["detected"]
        own = _membrane_floors(dict(mask_floor=0.8), mem)
        assert own["mask_floor_halves"] == [0.6 if d else 0.8 for d in want]
        assert own["mask_band_halves"] == [2.0 if d else 0.0 for d in want]
        assert own["mask_floor"] == 0.8 and "mask_band" not in own      # (the run's shared settings untouched)


def test_mask_band_recorded_from_the_engine():
    """membrane on, local_reg, band 2, one iteration with insertion best (the reported case): no graded reference is
    built, so the record says unused, not applied."""
    from test_noise_start import QUIET, _Loaded, _simulate
    s = _settings(membrane="on", local_reg=True, membrane_mask_band=2.0, n_iter=1, insertion="best")
    core = dict(local_reg=True, local_reg_opts=jobs.local_reg_opts(s))
    _, rec = jobs.membrane_args(s, core)
    assert rec["applied"]["mask_band"] == 2.0                       # (from the settings, before the run)
    n = 120
    x, ctf_p, optics, A, v, _ = _simulate(n=n, signal=1.0, noise=0.8, seed=2)
    ab.refine_particles(_Loaded(x, ctf_p, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v.clone()],
                        half=torch.arange(n) % 2, n_iter=1, res_start=15.0, step_start=3.0, step_min=1.5,
                        rescue_frac=0.0, **QUIET, **core)
    assert ab.refine_particles.last_graded_band == 0
    rec = jobs.mask_band_record(rec, ab.refine_particles.last_graded_band)
    assert "mask_band" not in rec["applied"] and "no graded reference" in rec["mask_band_unused"]
    rec = jobs.mask_band_record(dict(applied=dict(mask_floor=0.6, mask_band=2.0)), 4)
    assert rec["applied"]["mask_band"] == 2.0 and rec["graded_references"] == 4


def test_graded_mask_waits_only_in_an_annealed_run(monkeypatch):
    ap = dict(jobs.MEMBRANE_APPLY)
    assert not ab._membrane_settles(dict(apply=ap), dict(n=12), 6)                      # off: the default
    assert not ab._membrane_settles(dict(apply=ap, settle=2), None, 0)                  # no annealing
    assert not ab._membrane_settles(dict(apply=ap, settle=2), dict(n=12), 12)           # annealing done
    m = dict(apply=ap, settle=2)
    assert ab._membrane_settles(m, dict(n=12), 6) and m["waits"]
    s = jobs.Refine3DSettings()
    core = dict(local_reg=True, local_reg_opts=jobs.local_reg_opts(s))
    monkeypatch.delenv("CELERIS_MEMBRANE_SETTLE", raising=False)
    assert "settle" not in jobs.membrane_args(s, core)[0]
    monkeypatch.setenv("CELERIS_MEMBRANE_SETTLE", "2")
    assert jobs.membrane_args(s, core)[0]["settle"] == 2


def test_threshold_is_inclusive_and_probe_only_records(monkeypatch):
    # Exactly one of five voxels has mean fraction below 0.25. The other four are on the boundary.
    mask = torch.ones(5)
    info = dict(signal_fraction=torch.tensor([0.2, 0.25, 0.25, 0.25, 0.25]))
    evidence = lr.membrane_evidence(info, mask, RES)
    assert evidence["low_signal_pct"] == 20.0
    monkeypatch.setattr(lr, "half_evidence", lambda *a, **k: evidence.copy())
    for probe in (False, True):
        mem = dict(threshold=jobs.MEMBRANE_THRESHOLD, pending=True, trace=[], probe=probe)
        for it in range(2 if probe else 1):
            ab._membrane_decide(mem, (_Half(mask), _Half(mask)), mask, None, RES, N * APIX, N, 1, 0, it, lambda *_: None)
        assert mem["detected"] is (not probe) and mem["detected_halves"] == [not probe] * 2
        assert [ev["iteration"] for ev in mem["trace"]] == ([1, 2] if probe else [1])


def test_obsolete_switch_leaves_graded_references_and_refinement_identical(monkeypatch):
    """The simulated box cannot reach 6 Å. Allow detection earlier and include a disordered rim in the mask."""
    from test_noise_start import B, _Loaded, _simulate
    n = 120
    x, ctf, optics, A, v, _ = _simulate(n=n, noise=0.8, seed=2)
    r = torch.arange(B).float() - B // 2
    mask = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2 < 22 ** 2).float()
    graded = ab.graded_reference
    refs = []

    def capture(*args):
        ref, weight = graded(*args)
        refs.append((ref.numpy().tobytes(), weight.numpy().tobytes()))
        return ref, weight

    monkeypatch.setattr(ab, "graded_reference", capture)
    refine = ab.refine_particles

    def run(eligible=True):
        refs.clear()
        lines = []
        s = _settings(membrane_mask_band=2.0)
        core = _core(s)
        auto, _ = jobs.membrane_args(s, core)
        if eligible:
            auto["at_a"] = 30.0
        maps, poses, shifts, classes, fsc, res, vols = refine(
            _Loaded(x, ctf, optics), torch.arange(n), A.clone(), torch.zeros(n, 2), [v.clone()],
            half=torch.arange(n) % 2, n_iter=3, step_start=3.0, step_min=1.5, noise_start=True,
            solvent_mask=mask, solvent_from_a=30.0, membrane_auto=auto, log=lines.append, **core)
        record = refine.last_membrane
        if not eligible:
            assert record["detected"] is None and not refs and refine.last_graded_band == 0
            return
        assert record["detected"] and "mask_check" not in record and "check" not in record
        assert len(refs) == refine.last_graded_band >= 2 and refs[0] != refs[1]
        assert refine.last_sigma2 is not None and refine.last_noise_start
        assert not any("against the other half" in line for line in lines)
        outputs = (maps, poses, shifts, classes, fsc, refine.last_sigma2, *(vol.real() for vol in vols[0]))
        return ([a.numpy().tobytes() for a in outputs], res, refs.copy(), record, refine.last_graded_band,
                [line for line in lines if "membrane" in line or "graded alignment mask" in line])

    baseline = run()
    monkeypatch.setenv("CELERIS_MEMBRANE_CHECK", "1")
    assert run() == baseline
    monkeypatch.delenv("CELERIS_MEMBRANE_CHECK")
    run(eligible=False)  # a fresh call must not inherit the previous decision or band count


def test_job_reports_the_floor_but_no_unused_band(tmp_path, monkeypatch):
    from test_refine_maps_review import _imported
    prj, poses, particles = _imported(tmp_path, "membrane")
    r = torch.arange(48) - 24
    blob = torch.exp(-(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2) / 50)
    path = str(tmp_path / "start.mrc")
    ab._save_mrc(path, blob, 2.0)
    s = _settings(reference_map=path, membrane="on", membrane_mask_band=2.0, n_iter=1, insertion="best",
                  sharpen=False, local_res=False, scratch="off")
    job = jobs.refine3d_job(prj, particles, poses, None, s)
    monkeypatch.setenv("CELERIS_MEMBRANE_CHECK", "1")
    lines = []
    summary = jobs.run_refine3d(prj, job, log=lines.append)
    record = summary["membrane"]
    assert record["applied"] == dict(mask_floor=0.6, align_factor=2.0)
    assert "mask_band_unused" in record and "mask_check" not in record
    assert summary["local_reg"]["mask_floor"] == 0.6 and "mask_band" not in summary["local_reg"]
    assert not any("against the other half" in line for line in lines)
