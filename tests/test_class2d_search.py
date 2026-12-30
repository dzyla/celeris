# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D's alignment-search settings (jobs.SEARCH_KEYS: max_shift_a, max_trans_half, trans_div, max_offset_a, trans_far_a,
precenter_a, psi_step_min, psi_step_max, psi_factor, march_margin, hard_pose; docs/guide-spa.md "Alignment search").

Defaults must not change anything: a job made without the settings (or with them at their defaults) gives the engine
exactly the Params it got before they existed, and the speed presets keep their values. Explicit values reach the
engine through every front end (job, MCP, Session), old jobs reload with the defaults, and the job log says what was
searched. CPU only:

    CELERIS_DEVICE=cpu pytest -q tests/test_class2d_search.py
"""
import dataclasses
import json
import os
import sys

import numpy as np
import pytest

from celeris import engine, gpu, jobs, jobspec
from celeris.engine import SPEED_PRESETS, Classifier2D, Params
from celeris.project import Job

# what class2d_params returned for default settings before the search settings existed
OLD_DEFAULT_PARAMS = dict(polarity=0, particle_scale=False, preserve_rare=False, align_cap=True)
# engine values these settings must default to (engine.Params before the change)
ENGINE_DEFAULTS = dict(max_shift_a=16.0, max_trans_half=4, trans_div=4.0, max_offset_a=-1.0, precenter_a=0.0,
                       psi_step_min=2.0, psi_step_max=15.0, psi_factor=1.0, march_margin=0.0, hard_pose=None,
                       trans_far_a=0.0, align="both")
SETTING_DEFAULTS = dict(ENGINE_DEFAULTS, hard_pose="auto")        # (hard_pose auto = the engine's None: its own rule)
# balanced = the Class2D job's sampling (with trans_div 3 the CLI and the job would differ)
OLD_SPEED_PRESETS = dict(fast=dict(psi_factor=1.5, trans_div=2.5), balanced=dict(psi_factor=1.0, trans_div=4.0))


def test_defaults_are_the_engine_values_and_change_no_params():
    s = jobs.Class2DSettings()
    assert {k: getattr(s, k) for k in jobs.SEARCH_KEYS} == SETTING_DEFAULTS
    assert {k: getattr(Params(), k) for k in jobs.SEARCH_KEYS} == ENGINE_DEFAULTS
    assert set(jobs.SEARCH_KEYS) == set(ENGINE_DEFAULTS)
    assert jobs.class2d_params(s) == OLD_DEFAULT_PARAMS             # nothing new passed: the engine's own values
    assert jobs.class2d_search(s) == {}
    # the whole Params a job's session builds is the one it built before
    assert dataclasses.asdict(Params(diameter_a=180, max_res_a=8, **jobs.class2d_params(s))) == \
        dataclasses.asdict(Params(diameter_a=180, max_res_a=8, **OLD_DEFAULT_PARAMS))
    # a stored job from before the settings existed (no keys) reloads with the defaults
    old = {k: v for k, v in jobspec.params_of(s).items() if k not in jobs.SEARCH_KEYS}
    s_old = jobspec.settings_of(Job(1, "Class2D", "001_x", "x", old, [], "finished", "/tmp"), jobs.Class2DSettings)
    assert s_old == s and jobs.class2d_params(s_old) == OLD_DEFAULT_PARAMS


def test_speed_presets_unchanged_and_explicit_settings_win():
    assert SPEED_PRESETS == OLD_SPEED_PRESETS
    job = jobs.Class2DSettings()                    # the CLI's / MCP load_dataset's default is the job's sampling
    assert SPEED_PRESETS["balanced"] == dict(psi_factor=job.psi_factor, trans_div=job.trans_div)
    import inspect
    from celeris import cli, mcp_server
    tool = getattr(mcp_server.load_particles, "fn", mcp_server.load_particles)       # (the MCP tool that loads particles)
    assert inspect.signature(tool).parameters["speed"].default == "balanced"
    assert 'metavar="{fast,balanced}", default="balanced"' in inspect.getsource(cli.main)
    # "accurate" became the same as balanced: retired, still accepted, with a note (CLI and MCP print it)
    from celeris.engine import speed_preset
    assert speed_preset("accurate") == ("balanced", SPEED_PRESETS["balanced"],
                                        "speed 'accurate' is the same as 'balanced' now (retired): balanced used")
    assert speed_preset("fast") == ("fast", SPEED_PRESETS["fast"], "")
    with pytest.raises(ValueError):
        speed_preset("turbo")
    ap_src = inspect.getsource(cli.main)
    assert 'choices=("fast", "balanced", "accurate")' in ap_src            # old scripts' --speed accurate parses
    for name, preset in SPEED_PRESETS.items():
        # defaults leave a front end's preset alone ...
        p = Params(**dict(preset, **jobs.class2d_params(jobs.Class2DSettings())))
        assert (p.psi_factor, p.trans_div) == (preset["psi_factor"], preset["trans_div"]), name
        # ... a value the user set replaces the preset's
        s = jobs.Class2DSettings(trans_div=5.0, psi_factor=0.8)
        p = Params(**dict(preset, **jobs.class2d_params(s)))
        assert (p.psi_factor, p.trans_div) == (0.8, 5.0), name


def test_settings_round_trip_and_refusals():
    vals = dict(max_shift_a="40", max_trans_half="8", trans_div="3", max_offset_a="60", precenter_a="-1",
                psi_step_min="1.5", psi_step_max="12", psi_factor="0.8")
    c = jobspec.coerce(jobs.Class2DSettings, vals)                  # form strings, as a page sends them
    s = jobs.Class2DSettings(**c)
    assert s.max_trans_half == 8 and isinstance(s.max_trans_half, int) and s.precenter_a == -1.0
    p = json.loads(json.dumps(jobspec.params_of(s)))                # stored and read back
    s2 = jobspec.settings_of(Job(1, "Class2D", "001_x", "x", p, [], "finished", "/tmp"), jobs.Class2DSettings)
    assert s2 == s
    assert jobs.class2d_search(s2) == dict(max_shift_a=40.0, max_trans_half=8, trans_div=3.0, max_offset_a=60.0,
                                           precenter_a=-1.0, psi_step_min=1.5, psi_step_max=12.0, psi_factor=0.8)
    assert jobs.class2d_params(s2)["max_trans_half"] == 8
    prm = Params(**jobs.class2d_params(s2))
    assert (prm.max_shift_a, prm.max_trans_half, prm.precenter_a) == (40.0, 8, -1.0)
    with pytest.raises(ValueError, match="unknown settings"):
        jobspec.coerce(jobs.Class2DSettings, {"max_shfit_a": 40})
    with pytest.raises(ValueError, match="max_trans_half"):
        jobspec.coerce(jobs.Class2DSettings, {"max_trans_half": "2.5"})
    for bad in (dict(trans_div=0), dict(max_shift_a=-4), dict(psi_step_min=0), dict(psi_factor=0),
                dict(max_trans_half=-1), dict(psi_step_min=10, psi_step_max=5), dict(precenter_a=-3),
                dict(max_offset_a=-0.5)):
        with pytest.raises(ValueError, match=next(iter(bad)).split("_step")[0]):
            jobs.class2d_search(jobs.Class2DSettings(**bad))


def test_job_made_with_search_settings(tmp_path):
    sys.path.insert(0, os.path.dirname(__file__))
    from fidelity_project import build
    P = build(tmp_path)
    prj = P["prj"]
    j = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"precenter_a": "-1", "max_shift_a": 40,
                                                                    "max_trans_half": 8})
    s = jobspec.settings_of(prj.job(j.id), jobs.Class2DSettings)
    assert jobs.class2d_search(s) == dict(max_shift_a=40.0, max_trans_half=8, precenter_a=-1.0)
    with pytest.raises(ValueError, match="trans_div"):
        jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"trans_div": 0})
    j0 = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {})
    assert jobs.class2d_params(jobspec.settings_of(prj.job(j0.id), jobs.Class2DSettings)) == OLD_DEFAULT_PARAMS


def test_mcp_tools_pass_the_search(monkeypatch):
    from types import SimpleNamespace
    from celeris import mcp_server
    captured = {}
    monkeypatch.setattr(mcp_server, "_p", lambda: object())
    monkeypatch.setattr(jobs, "class2d_job", lambda prj, particles, s, label: captured.update(s=s)
                        or SimpleNamespace(name="002_class2d"))
    monkeypatch.setattr(mcp_server, "_background_job", lambda *a: None)
    mcp_server.classify_job("001_extract", n_classes=12, settings={"precenter_a": -1, "max_trans_half": "8"})
    s = captured["s"]
    assert (s.n_classes, s.precenter_a, s.max_trans_half) == (12, -1.0, 8)
    mcp_server.classify_job("001_extract")
    assert jobs.class2d_params(captured["s"]) == OLD_DEFAULT_PARAMS
    with pytest.raises(ValueError, match="unknown settings"):
        mcp_server.classify_job("001_extract", settings={"precentre_a": -1})
    mcp_server.classify_job("001_extract", settings={"n_classes": 100, "seeds": 2})   # settings win over the defaults
    assert (captured["s"].n_classes, captured["s"].seeds) == (100, 2)               # (were replaced by 50 / 1)
    assert "error" in json.loads(mcp_server.classify_job("001_extract", n_classes=20, settings={"n_classes": 100}))

    class Ses:
        def classify(self, name, **kw):
            captured["classify"] = kw
            return {}
    monkeypatch.setattr(mcp_server, "_s", lambda: Ses())
    mcp_server.classify("r1", n_classes=5, search={"max_shift_a": 30, "psi_factor": "0.5"})
    assert captured["classify"] == dict(K=5, seeds=1, on="all", max_shift_a=30.0, psi_factor=0.5)
    assert "error" in json.loads(mcp_server.classify("r1", search={"n_classes": 3}))


def test_resolve_search():
    p = Params(diameter_a=200, max_offset_a=-1, precenter_a=-1)
    engine.resolve_search(p)
    assert (p.max_offset_a, p.precenter_a) == (50.0, 30.0)
    p = Params(diameter_a=200, max_offset_a=20, precenter_a=-1)
    engine.resolve_search(p)
    assert (p.max_offset_a, p.precenter_a) == (20.0, 20.0)
    p = Params(diameter_a=200, max_offset_a=60, precenter_a=0)
    engine.resolve_search(p)
    assert (p.max_offset_a, p.precenter_a) == (60.0, 0.0)


def _off_centre(n=3000, radius_a=35.0, noise=1.6, seed=5, b=80, apix=4.0):
    """Three synthetic particle types (no CTF), random in-plane angles, each image's particle radius_a off the box
    centre in a random direction."""
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    labels = np.arange(n) % 3
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    specs = [[(-8, 0, 3, 1), (0, 0, 3, 1), (8, 0, 3, 1), (8, 8, 3, 1)],
             [(-9, -6, 3, 1), (0, -6, 3, 1), (9, -6, 3, 1), (0, 4, 4, 1.2)],
             [(-7, 6, 5, 1.3), (7, 6, 3, .8), (0, -8, 2.5, 1)]]
    bases = torch.stack([sum(a * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)) for cx, cy, s, a in sp)
                         for sp in specs])
    angles = torch.rand(n, generator=g) * 360
    phi = torch.rand(n, generator=g) * 2 * np.pi
    off = torch.stack([torch.cos(phi), torch.sin(phi)], 1) * radius_a / apix
    fy, fx = engine.freqs(b, "cpu")
    rot = F.grid_sample(bases[labels, None], engine.rot_grid(angles, b, b), align_corners=False)[:, 0]
    phase = fy[:, None] * off[:, 1, None, None] + fx[None] * off[:, 0, None, None]
    sig = torch.fft.irfft2(torch.fft.rfft2(rot) * torch.exp(-2j * torch.pi / b * phase), s=(b, b))
    images = (sig + noise * torch.randn(sig.shape, generator=g)).numpy()

    class Source:
        N, box, polarity_hint = n, b, "white"

        def chunks(self, **kwargs):
            for s in range(0, n, 512):
                yield np.arange(s, min(n, s + 512)), images[s:s + 512]

    src = Source()
    src.apix, src.optics = apix, engine.Optics(300., 2.7, .1, no_ctf=True)
    src.ctf = np.tile(np.array([0, 0, 0, 0, 0, 1], np.float32), (n, 1))
    return src, labels


def test_search_settings_reach_the_engine_and_its_log():
    """Particles 35 A off-centre (noise 1.6, mask 180 A, K 3, CPU), one full-pass iteration: the wider search
    (max_shift_a 40, max_trans_half 8) moves them further than the default one (median |offset| when written: default
    25.6 A, wider 36.2 A), and the log names the search of the first and last iteration.

    Not asserted, because it was not there to assert: on this synthetic set the defaults already reach the offsets
    within two iterations (median |offset| 33.5 A), and 15-iteration classifications did not sort better with a wider
    search or pre-centring - accuracy over seeds 0-5, defaults 0.716 / 0.813 / 0.847 / 0.844 / 0.826 / 0.840 (mean
    0.815), max_shift_a 40 + max_trans_half 8 mean 0.783, precenter_a -1 0.738, both 0.815; the same particles centred,
    defaults 0.718. Seed-to-seed spread (0.49-0.85) is larger than any difference between the settings."""
    src, labels = _off_centre()

    def run(s, n_iter):
        lines = []
        prm = Params(diameter_a=180, max_res_a=12, seed=0, n_iter=n_iter, n_full_iter=n_iter, batch_per_class=0,
                     hard_pose=True, **dict(jobs.class2d_params(s), polarity=1))
        clf = Classifier2D(src, prm, devices=[gpu.default()], log=lines.append)
        clf.run(n_classes=3, seed=0)
        return np.median(np.hypot(*clf.offsets.numpy().T)), [x for x in lines if x.startswith("[search]")]

    wide = jobs.Class2DSettings(max_shift_a=40, max_trans_half=8)
    (r_d, log_d), (r_w, log_w) = run(jobs.Class2DSettings(), 1), run(wide, 1)
    assert r_w >= r_d + 5, (r_d, r_w)
    assert "shifts +-15.0 A around each particle's offset in 5 x 5 steps of 7.50 A" in log_d[0], log_d
    assert "shifts +-37.5 A around each particle's offset in 11 x 11 steps of 7.50 A" in log_w[0], log_w
    assert "total offset <= 45.0 A" in log_d[0] and "pre-centred" not in log_d[0]
    _, log3 = run(jobs.Class2DSettings(precenter_a=-1), 3)
    assert [x.split(":")[0] for x in log3] == ["[search] it 1", "[search] it 3"], log3
    assert "first visit pre-centred within 27.0 A" in log3[0]


def test_march_margin_and_hard_pose_settings():
    """march_margin and hard_pose: passed only when set (auto / 0 leave the engine's rule and value), refused when no
    engine could run them, and given to a Session's classify they hold for its next run."""
    from types import SimpleNamespace
    from celeris.session import Session
    for hp, want in (("auto", {}), ("on", dict(hard_pose=True)), ("OFF", dict(hard_pose=False))):
        assert jobs.class2d_search(jobs.Class2DSettings(hard_pose=hp)) == want
    assert jobs.class2d_search(jobs.Class2DSettings(march_margin=10)) == dict(march_margin=10.0)
    assert jobs.class2d_params(jobs.Class2DSettings(march_margin=0.0, hard_pose="auto")) == OLD_DEFAULT_PARAMS
    with pytest.raises(ValueError, match="hard_pose"):
        jobs.class2d_search(jobs.Class2DSettings(hard_pose="maybe"))
    with pytest.raises(ValueError, match="march_margin"):
        jobs.class2d_search(jobs.Class2DSettings(march_margin=-2))
    c = jobspec.coerce(jobs.Class2DSettings, dict(march_margin="10", hard_pose="on"))
    prm = Params(**jobs.class2d_params(jobs.Class2DSettings(**c)))
    assert (prm.march_margin, prm.hard_pose) == (10.0, True)
    # Session.classify: an explicit hard_pose survives the run's automatic rule; None hands it back to the rule
    ses = Session.__new__(Session)
    ses.clf = SimpleNamespace(p=Params(), _auto_hard=True)
    ses._need, ses._particles, ses._advance = (lambda: None), (lambda on: np.arange(3)), (lambda: {})
    ses.classify("r", hard_pose=False, march_margin=10.0)
    assert ses.clf._auto_hard is False and ses.clf.p.hard_pose is False and ses.clf.p.march_margin == 10.0
    ses.classify("r", hard_pose=None)
    assert ses.clf._auto_hard is True


def test_march_margin_and_hard_pose_reach_the_engine_and_its_log(monkeypatch):
    """The engine runs what the settings say, and the [search] line names the pose mode and what set the alignment
    resolution (2 iterations on the synthetic set, CPU)."""
    from celeris import mcp_server
    src, _ = _off_centre(n=900)

    def run(s):
        lines = []
        prm = Params(diameter_a=180, max_res_a=8, seed=0, n_iter=4, n_full_iter=1,
                     **dict(jobs.class2d_params(s), polarity=1))
        clf = Classifier2D(src, prm, devices=[gpu.default()], log=lines.append)
        clf.run(n_classes=3, seed=0)
        return clf, [x for x in lines if x.startswith("[search]")]

    clf, log = run(jobs.Class2DSettings())
    assert clf.p.hard_pose is False and "soft pose" in log[0] and "march_margin 0 shells" in log[0], log
    clf, log = run(jobs.Class2DSettings(hard_pose="on", march_margin=10))
    assert clf.p.hard_pose is True and clf.p.march_margin == 10.0
    assert "hard pose" in log[0] and "march_margin 10 shells" in log[-1], log
    # MCP classify: words to engine values
    got = {}

    class Ses:
        def classify(self, name, **kw):
            got.update(kw)
            return {}
    monkeypatch.setattr(mcp_server, "_s", lambda: Ses())
    mcp_server.classify("r1", search={"hard_pose": "on", "march_margin": "10"})
    assert (got["hard_pose"], got["march_margin"]) == (True, 10.0)
    assert "error" not in mcp_server.classify("r1", search={"hard_pose": "auto"}) and got["hard_pose"] is None


def test_trans_far_ring():
    """trans_far_a: off by default (the grid as before, nothing passed), refused below 0; on, every 2nd step beyond the
    local grid out to the distance, in the soft- and the hard-pose (local refinement) search, named in the [search]
    line; and it lets particles 35 A off-centre move further in one iteration than the local grid does."""
    assert jobs.class2d_search(jobs.Class2DSettings(trans_far_a=0)) == {}
    assert jobs.class2d_search(jobs.Class2DSettings(trans_far_a="30")) == dict(trans_far_a=30.0)
    with pytest.raises(ValueError, match="trans_far_a"):
        jobs.class2d_search(jobs.Class2DSettings(trans_far_a=-5))
    assert jobs.class2d_search(jobs.Class2DSettings(trans_far_a=-1)) == dict(trans_far_a=-1.0)   # -1: automatic
    from celeris.engine import resolve_search
    pa = Params(diameter_a=250, trans_far_a=-1)
    resolve_search(pa)
    assert abs(pa.trans_far_a - 30.0) < 1e-9          # 0.12 x the mask diameter: 30 A for 250 A, as measured
    src, _ = _off_centre(n=900)

    def run(s, hard=True):
        lines = []
        prm = Params(diameter_a=180, max_res_a=12, seed=0, n_iter=1, n_full_iter=1, batch_per_class=0, hard_pose=hard,
                     **dict(jobs.class2d_params(s), polarity=1))
        clf = Classifier2D(src, prm, devices=[gpu.default()], log=lines.append)
        st = clf._iter_settings(0)["tgrid"].tolist()
        clf.run(n_classes=3, seed=0)
        return np.median(np.hypot(*clf.offsets.numpy().T)), st, [x for x in lines if x.startswith("[search]")]

    r_d, g_d, log_d = run(jobs.Class2DSettings())
    assert g_d == [-15.0, -7.5, 0.0, 7.5, 15.0]
    r_f, g_f, log_f = run(jobs.Class2DSettings(trans_far_a=40))
    assert g_f == [-45.0, -30.0, -15.0, -7.5, 0.0, 7.5, 15.0, 30.0, 45.0], g_f
    assert ("shifts +-15.0 A around each particle's offset in steps of 7.50 A and every 2nd step out to +-45.0 A "
            "(trans_far_a 40; 9 x 9 positions), the best refined within +-7.50 A") in log_f[0], log_f
    assert r_f >= r_d + 5, (r_d, r_f)
    # a ring the local grid already reaches (automatic: 0.12 x a 100 A mask = 12 A, on a 7.5 A step): no ring, the
    # local grid - its first iteration raised "upper bound and lower bound inconsistent with step sign"
    prm = Params(diameter_a=100, max_res_a=12, seed=0, n_iter=1, n_full_iter=1, batch_per_class=0, hard_pose=True,
                 **dict(jobs.class2d_params(jobs.Class2DSettings(trans_far_a=-1)), polarity=1))
    clf = Classifier2D(src, prm, devices=[gpu.default()], log=lambda *a: None)
    assert clf._iter_settings(0)["tgrid"].tolist() == [-15.0, -7.5, 0.0, 7.5, 15.0]
    _, g_s, log_s = run(jobs.Class2DSettings(trans_far_a=30), hard=False)
    assert g_s == [-30.0, -15.0, -7.5, 0.0, 7.5, 15.0, 30.0] and "7 x 7 positions)" in log_s[0], log_s
