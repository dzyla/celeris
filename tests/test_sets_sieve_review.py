# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Checks of ParticleSets, RebalanceViews, Sieve, MapScore, ParticleCurve, SimulateParticles, Projections:
CPU regression tests, one per fixed fault."""
from __future__ import annotations

import numpy as np
import pytest


def test_sieve_help_names_the_quarter_map_it_scores_against():
    """Sieve scores each particle against the map of the other quarter of its own half set (sieve.py run_sieve); the
    form's description, its "typical" text and the job guidance said the other half set's map / each other's maps."""
    from celeris import jobguide, uimeta
    t = uimeta.TYPES["Sieve"]
    for text in (t["blurb"], t["typical"], " ".join(jobguide.WHEN["Sieve"].values())):
        low = text.lower()
        assert "other half set's map at" not in low and "each other's maps" not in low, text
    assert "quarter" in t["blurb"]


def test_sieve_choose_best_help_states_the_rule_better_applies():
    """sieve.better: a round replaces the kept one only when its band FSC is higher by more than GAIN and its crossing is
    coarser than neither the kept round's nor the full set's. The form said "the highest FSC in the top band whose
    resolution is not coarser than all particles'": a 4.00 A round at band 0.60 after a kept 3.80 A round at 0.50 (full
    set 4.00 A / 0.40) is not kept."""
    from celeris import sieve as sv
    from celeris import uimeta
    r0 = dict(d=4.0, band=0.40)
    r1 = dict(d=3.8, band=0.50)
    r2 = dict(d=4.0, band=0.60)
    assert sv.better(r1, r0, r0) and not sv.better(r2, r1, r0)      # the rule as coded
    h = uimeta.TYPES["Sieve"]["fields"]["choose"]
    text = h["help"]
    assert "best one so far" in text and "0.001" in text, text
    # a 3.81 A round after a kept 3.80 A one (full set 4.00 A) with a band gain is kept: the 0.5 % tolerance
    # (RES_TOL) and the same-FSC rule must be in the help, not "coarser than neither"
    r3 = dict(d=3.81, band=0.52)
    assert sv.better(r3, r1, r0) and sv.RES_TOL == 0.005
    assert not sv.better(dict(r3, fsc_source="unmasked"), r1, r0)
    assert "0.5 %" in text and "another FSC" in text and "coarser than neither" not in text, text


# ------------------------------------------------------------------------------------------- a tiny posed project
def _posed_project(tmp, n_per_mic=(600, 600), filament=True, box=16, apix=2.0, seed=0, tilt=None, fit=None, rot=None):
    """An Extract (one filament per micrograph when `filament`) and a Refine3D-like table of poses with half sets: half
    set = micrograph. Images are noise: enough for every check that runs before the images are read."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(n_per_mic)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (9000, 9000),
                           pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=apix, box_a_used=box * apix, particle_a=20.0,
                                     dark=True), [mc], "sim")
    rng = np.random.default_rng(seed)
    uids, movie = [], []
    for i, (mid, k) in enumerate(zip(mids, n_per_mic)):
        xy = np.stack([100.0 + 10.0 * np.arange(k), np.full(k, 4000.0)], 1)
        cols = dict(score=np.ones(k))
        if filament:
            cols.update(filament_id=np.ones(k, np.int64), track_len_a=10.0 * apix * np.arange(k),
                        psi_prior_deg=np.zeros(k))
        x = rng.standard_normal((k, box, box)).astype(np.float32)
        uids.append(prj.add_particles(ex, mid, xy, x, apix, columns=cols))
        movie.append(np.full(k, mid))
    prj.consolidate(ex)
    n = sum(n_per_mic)
    prj.set_status(ex, "finished", dict(particles=n, box=box))
    uid, movie = np.concatenate(uids), np.concatenate(movie)
    half = np.concatenate([np.full(k, i % 2) for i, k in enumerate(n_per_mic)]).astype(np.uint8)
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    tl = np.degrees(np.arccos(rng.uniform(-1, 1, n))) if tilt is None else np.broadcast_to(tilt, n).astype(float)
    rt = rng.uniform(-180, 180, n) if rot is None else np.broadcast_to(rot, n).astype(float)
    prj.table(tj, "particles").write(dict(uid=uid, rot=rt, tilt=tl,
                                          psi=rng.uniform(-180, 180, n), shift_x_a=np.zeros(n), shift_y_a=np.zeros(n),
                                          half=half, fit=(np.ones(n, np.float32) if fit is None else
                                                          np.asarray(fit, np.float32)), used=np.ones(n, bool)), movie)
    prj.set_status(tj, "finished", dict(resolution_a=8.0, sym="C1"))
    return prj, ex, tj



def test_sieve_run_again_and_copy_take_the_input_it_was_made_from(tmp_path):
    """Sieve's input is called `refine`, but make() stored only `particles` and `poses`: input_refs gave None and Run
    again (jobs.rerun / scheduler.queue_rerun) failed in Project.job(None); Copy's form had no input."""
    from celeris import jobs, scheduler
    from celeris import sieve as sv
    from celeris.jobspec import input_refs
    prj, ex, tj = _posed_project(tmp_path, filament=False)
    spec = jobs.registry()["Sieve"]
    j = spec.make(prj, tj.id, sv.SieveSettings(remove_share=0.2))
    assert input_refs(spec, prj.job(j.id).params) == [tj.id]
    prj.set_status(j, "finished", {})
    j2, _ = jobs.rerun(prj, j.id, log=lambda *a, **k: None)
    assert (j2.params["particles"], j2.params["poses"], j2.params["remove_share"]) == (ex.id, tj.id, 0.2)
    j3 = scheduler.queue_rerun(prj, j.id)
    assert (j3.params["particles"], j3.params["poses"]) == (ex.id, tj.id)


def _dash_numbers(job):
    """dash.js numbers(j) (the job page's key numbers), run with node."""
    import json
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    src = (Path(__file__).parents[1] / "celeris/web/dash.js").read_text(encoding="utf-8")
    fn = src[src.index("function resolution(s)"):src.index("// a job page opens from what the page has")]
    r = subprocess.run([node, "-e", fn + "\nprocess.stdout.write(JSON.stringify(numbers(JSON.parse("
                        "require('fs').readFileSync(0, 'utf8')))));"], input=json.dumps(job), capture_output=True,
                       text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_sieve_page_compares_kept_and_all_by_one_rule():
    """The Sieve page's key numbers put the kept set's headline (shell rule) beside all_resolution_a (interpolated): on
    one curve the shell rule reads coarser, so a kept round 0 read as worse than all particles. Now both by the shell
    rule (all_resolution_shell_a), else both interpolated and said so - as sieve.key does for the job list."""
    base = dict(particles=18000, particles_in=30000, resolution_a=2.924, resolution_solvent_mask_a=2.924,
                all_resolution_a=2.90, kept_resolution_interp_a=2.90, chosen_round=0)
    k = {c: v for v, u, c, *_ in _dash_numbers(dict(type="Sieve", summary=dict(base, all_resolution_shell_a=2.924, rounds=[
        dict(round=0, resolution_shell_a=2.924)])))}
    assert k["resolution, kept particles"] == "2.92" == k["all particles (same mask)"], k
    # round 0 kept, shell number 2.9254 -> headline 2.93 (round(, 2)) beside 2.925 -> "2.92"; one source now
    k = {c: v for v, u, c, *_ in _dash_numbers(dict(type="Sieve", summary=dict(base, resolution_a=2.93,
                                                                           resolution_solvent_mask_a=2.93,
                                                                           all_resolution_shell_a=2.925, rounds=[
        dict(round=0, resolution_shell_a=2.925)])))}
    assert k["resolution, kept particles"] == k["all particles (same mask)"], k
    k = {c: v for v, u, c, *_ in _dash_numbers(dict(type="Sieve", summary=base))}          # a job without the shell number
    assert k["resolution, kept particles (interpolated)"] == "2.90" == k["all particles (same mask, interpolated)"], k


def test_mapscore_auto_select_with_no_particle_above_the_threshold(tmp_path):
    """MapScore auto_select: when no particle scores above the default threshold, finish() marked the job finished and
    then keep() raised "no particle is kept" (a finished job without its Select, the exception after it; MCP's wrapper
    marked it failed). Now the job finishes with a warning that no Select was made."""
    from celeris import mapscore as ms
    prj, ex, tj = _posed_project(tmp_path, filament=False)
    j = ms.mapscore_job(prj, ex.id, tj.id, ms.MapScoreSettings(auto_select=True))
    uid = prj.table(tj, "particles").read(["uid"])["uid"]
    rng = np.random.default_rng(1)
    ctrl = rng.normal(0.5, 0.05, len(uid)).astype(np.float32)
    score = np.full(len(uid), 0.1, np.float32)                  # every particle below every control
    movie = np.asarray(prj.particles(ex)["movie_id"], np.int64)
    s = ms.finish(prj, j, uid, movie, score, ctrl, log=lambda *a, **k: None)
    assert s["kept"] == 0 and prj.job(j.id).status == "finished"
    assert any("no Select" in w for w in prj.summary_of(prj.job(j.id)).get("warnings", []))
    assert not [r for r in prj.jobs("Select").itertuples()]


def test_mapscore_auto_select_leaves_the_choice_to_a_select_queued_before_it_finished(tmp_path, monkeypatch):
    """A Select queued on a MapScore job until it is marked finished makes the choice: finish() looks at the queue after
    set_status (the usual order). The queue was looked at before, so a Select queued in between
    and auto_select both made a Select."""
    from celeris import mapscore as ms
    prj, ex, tj = _posed_project(tmp_path, filament=False)
    j = ms.mapscore_job(prj, ex.id, tj.id, ms.MapScoreSettings(auto_select=True))
    uid = prj.table(tj, "particles").read(["uid"])["uid"]
    rng = np.random.default_rng(1)
    ctrl = rng.normal(0.0, 0.05, len(uid)).astype(np.float32)
    score = np.full(len(uid), 1.0, np.float32)                  # every particle above every control
    movie = np.asarray(prj.particles(ex)["movie_id"], np.int64)
    queued, made = [], []
    set0 = prj.set_status

    def set_status(job, status, *a, **k):
        out = set0(job, status, *a, **k)
        if status == "finished":
            queued.append(True)                                 # a Select queued as the job is published
        return out
    monkeypatch.setattr(prj, "set_status", set_status)
    monkeypatch.setattr(ms, "_queued_selects", lambda p, m: [object()] if queued else [])
    def keep(*a, **k):
        made.append(1)
        raise AssertionError("auto_select made a Select beside the queued one")
    monkeypatch.setattr(ms, "keep", keep)
    s = ms.finish(prj, j, uid, movie, score, ctrl, log=lambda *a, **k: None)
    assert s["kept"] > 0 and not made


def test_mapscore_runs_on_particles_in_a_box_under_16_px(tmp_path):
    """MapScore's working box was at least 16 px also for smaller particle boxes; their spectra are only cropped, so a
    12 px box met a 16 px CTF: RuntimeError (shape mismatch) on the first chunk. The working box is now at most the
    particles' box."""
    import torch
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris import mapscore as ms
    prj, ex, tj = _posed_project(tmp_path, n_per_mic=(120, 120), filament=False, box=12, apix=2.0)
    c = torch.arange(12, dtype=torch.float32) - 6
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    ab._save_mrc(tj.out("map.mrc"), (x * x + y * y + z * z < 16).float(), 2.0)
    spec = jobs.registry()["MapScore"]
    j = spec.make(prj, ex.id, tj.id, ms.MapScoreSettings())
    spec.run(prj, j, log=lambda *a, **k: None)
    assert prj.summary_of(prj.job(j.id))["particles"] == 240


def test_mapscore_shift_help_says_the_search_is_in_whole_pixels():
    """Scorer.s = max(1, round(shift_a / working pixel)): shift_a 0 still searches +-1 working pixel (~9 A at the
    default 20 A), and rounding can pass the value. The form said "Largest shift searched"; it now says how it is
    searched."""
    from celeris import uimeta
    h = uimeta.TYPES["MapScore"]["fields"]["shift_a"]["help"]
    assert "at least one" in h and "pixel" in h, h


def test_particlesets_time_split_into_as_many_sets_as_micrographs(tmp_path):
    """split time, n_sets 3, three micrographs of 4, 1, 1 particles in import order: the midpoint rule put them in
    subsets 1, 2, 2 and the job refused ("3 micrographs cannot fill 3 subsets") though one micrograph per subset is a
    partition in time order. Splits the midpoint rule fills are unchanged (the test's 5, 5, 5 control)."""
    from celeris import jobs
    from celeris.particlesets import ParticleSetsSettings, _split
    import pandas as pd
    rows = pd.DataFrame(dict(movie_id=np.repeat([7, 8, 9], [4, 1, 1])))
    s = ParticleSetsSettings(split="time", n_sets=3)
    assert _split(rows, s, np.random.default_rng(0)).tolist() == [0, 0, 0, 0, 1, 2]
    even = pd.DataFrame(dict(movie_id=np.repeat([7, 8, 9], 5)))
    assert _split(even, s, np.random.default_rng(0)).tolist() == [0] * 5 + [1] * 5 + [2] * 5
    # the job itself
    prj, ex, tj = _posed_project(tmp_path, n_per_mic=(4, 1, 1), filament=False)
    j = jobs.new_job(prj, "ParticleSets", {"particles": [str(ex.id)]}, dict(split="time", n_sets=3), "")
    jobs.registry()["ParticleSets"].run(prj, j, log=lambda *a: None)
    sizes = [r["particles"] for r in prj.summary_of(prj.job(j.id))["subset_table"]]
    assert sizes == [4, 1, 1]


def test_particlesets_writes_the_number_of_image_files_asked_for(tmp_path):
    """stacks write, n_stacks 4 on 5 particles: ceil(5 / 4) = 2 per file made 3 files. Now 4 (sizes 2, 1, 1, 1 at most
    one apart); a count the ceiling rule meets (15 particles in 3 files) is written as before."""
    from celeris import jobs
    prj, ex, tj = _posed_project(tmp_path, n_per_mic=(3, 2), filament=False)
    for n_stacks, files in ((4, 4), (2, 2)):
        j = jobs.new_job(prj, "ParticleSets", {"particles": [str(ex.id)]},
                         dict(stacks="write", n_stacks=n_stacks, dtype="float32"), "")
        jobs.registry()["ParticleSets"].run(prj, j, log=lambda *a: None)
        j = prj.job(j.id)
        assert prj.summary_of(j)["stacks_written"] == files
        p = prj.particles(prj.job(j.params["source"]))
        assert p["stack"].nunique() == files and len(p) == 5


def test_projections_of_one_orientation(tmp_path):
    """Projections mode list with one orientation: the stack and STAR were written, then the figure's sample read the
    one-image MRC back as a 2D array, indexed it as a stack and gave imshow one row (TypeError: invalid shape)."""
    from celeris import jobs
    from celeris.maputil import write_mrc
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    c = np.arange(24) - 12
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    write_mrc(str(tmp_path / "map.mrc"), np.exp(-((xx - 3) ** 2 + yy ** 2 + zz ** 2) / 20.0).astype(np.float32), 2.0)
    reg = jobs.registry()
    im = jobs.new_job(p, "ImportMap", {}, dict(path=str(tmp_path / "map.mrc")))
    reg["ImportMap"].run(p, im, log=lambda *a: None)
    j = jobs.new_job(p, "Projections", {"map": im.id}, dict(mode="list", angles="0 0 0"))
    s = reg["Projections"].run(p, j, log=lambda *a: None)
    assert s["projections"] == 1 and p.job(j.id).find("projections.png")


def test_projections_plot_puts_a_negative_rot_on_its_axis():
    """The page's direction plot drew a listed rot of -90 deg at -90 on its fixed -5 to 365 deg axis: the point and its
    selection ring were off the plot (sampling.png wraps rot to 0-360). The page now plots plotRot(rot)."""
    import json
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    js = str(Path(__file__).parents[1] / "celeris/web/projections.js")
    src = ("globalThis.window = {}; require(process.argv[1]); const f = window.CelerisProjections.plotRot;"
           "process.stdout.write(JSON.stringify([-90, 0, 360, 725.5, 180].map(f)));")
    r = subprocess.run([node, "-e", src, js], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [270, 0, 0, 5.5, 180]
    text = Path(js).read_text(encoding="utf-8")
    assert "x.push(plotRot(A[i][0]))" in text and "x: [plotRot(A[sel][0])]" in text


def test_particlecurve_nyquist_flag_is_labelled_with_the_limit_it_uses():
    """run_particle_curve flags a target past 2 x the particles' pixel size (target_table(..., 2 * src.apix)), not past
    the job's working box: particles at 1 A/px, curve at 2 A/px, a 3 A target is not flagged. The page's tooltip said
    "past this job's Nyquist: not measurable in this box"."""
    import inspect
    from pathlib import Path
    from celeris import particlecurve as pc
    assert "target_table(fit, n, TARGETS_A, s.target_a, 2.0 * float(src.apix))" in inspect.getsource(pc.run_particle_curve)
    js = (Path(pc.__file__).parent / "web" / "particlecurve.js").read_text(encoding="utf-8")
    assert "past this job" not in js and "past the particles" in js


def test_rebalanceviews_that_would_keep_no_particle_is_refused(tmp_path):
    """RebalanceViews counts each particle at all its symmetry copies: every particle on the C2 axis (tilt 0) puts both
    copies in one bin, and cap count 1 gives that bin a quota of floor(1/2) = 0. Main wrote a Select of no particle and
    finished; the job now refuses before writing a Select, saying why."""
    from celeris import jobs
    prj, ex, tj = _posed_project(tmp_path, n_per_mic=(3, 3), filament=False, tilt=0.0)
    j = jobs.new_job(prj, "RebalanceViews", {"particles": tj.id}, dict(sym="C2", cap="count", cap_count=1))
    with pytest.raises(ValueError, match="no particle"):
        jobs.registry()["RebalanceViews"].run(prj, j, log=lambda *a, **k: None)
    assert not [r for r in prj.jobs("Select").itertuples()]


def test_simulate_snr_help_says_where_the_noise_level_comes_from():
    """Simulator.set_noise sets sigma from the first PILOT (512) particles' clean images: with listed poses the list's
    first 512 in its order (reordering a list changes the noise level). The form said "averaged over the set"."""
    from celeris import simulate, uimeta
    assert simulate.PILOT == 512
    h = uimeta.TYPES["SimulateParticles"]["fields"]["snr"]["help"]
    assert "averaged over the set" not in h and "first 512" in h, h


def test_simulate_says_when_a_defocus_was_raised_to_its_floor(tmp_path):
    """draw() raises every mean defocus below astigmatism_a / 2 + 100 A to that floor (no overfocused particle), while
    check() accepts a range down to astigmatism_a / 2 + 4 x defocus_spread_a: defocus 0.011 um with the default 200 A
    astigmatism wrote U / V 300 / 100 A instead of 210 / 10 A, and the summary still showed the range asked for. The
    values are unchanged; the summary now warns how many particles were raised (none in a default run)."""
    from celeris import jobs
    from celeris.maputil import write_mrc
    from celeris.project import Project
    from celeris import simulate as sm
    p = sm.draw(sm.SimulateSettings(defocus_min_um=0.011, defocus_max_um=0.011), 10, 16, 2.0)
    assert np.allclose(p["defocus_u"], 300.0) and p["defocus_raised"] == 10
    assert sm.draw(sm.SimulateSettings(), 10, 16, 2.0)["defocus_raised"] == 0
    prj = Project(str(tmp_path / "prj"))
    c = np.arange(24) - 12
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    write_mrc(str(tmp_path / "map.mrc"), np.exp(-((xx - 3) ** 2 + yy ** 2 + zz ** 2) / 20.0).astype(np.float32), 2.0)
    reg = jobs.registry()
    im = jobs.new_job(prj, "ImportMap", {}, dict(path=str(tmp_path / "map.mrc")))
    reg["ImportMap"].run(prj, im, log=lambda *a, **k: None)
    j = jobs.new_job(prj, "SimulateParticles", {"map": im.id}, dict(n_particles=20, defocus_min_um=0.011,
                                                                    defocus_max_um=0.011))
    s = reg["SimulateParticles"].run(prj, j, log=lambda *a, **k: None)
    assert any("overfocused" in w for w in s["warnings"]), s["warnings"]
    # 0.011 - 0.021 um, the floor (200 A) inside the range asked for: no claim that it is outside
    j = jobs.new_job(prj, "SimulateParticles", {"map": im.id}, dict(n_particles=40, defocus_min_um=0.011,
                                                                    defocus_max_um=0.021, per_micrograph=1))
    s = reg["SimulateParticles"].run(prj, j, log=lambda *a, **k: None)
    w = [x for x in s["warnings"] if "overfocused" in x]
    assert w and not any("outside" in x for x in w), s["warnings"]


def test_particlesets_reference_join_refuses_one_file_read_with_both_signs(tmp_path):
    """Two imports read disjoint slices of one .mrcs in place, one with protein dark (sign -1), one white. A join with
    the default stacks "reference" kept one stack entry per path with one sign (the last), so one import's particles
    were read inverted. It now refuses and names stacks "write"; a join whose files keep one sign is unchanged, and
    stacks "write" gives every particle as its input read it."""
    import mrcfile
    from celeris import jobs, particlestore
    from celeris.project import particle_uids
    import test_particle_sets as T               # (tests/ is on the path; a `tests` package of site-packages may shadow ours)
    prj = T.Project(str(tmp_path / "prj"))
    particlestore.set_project_format(prj, "mrcs")
    rng = np.random.default_rng(1)
    mc, mids = T._movies(prj, tmp_path, "s", 2)
    raw = rng.normal(size=(8, T.BOX, T.BOX)).astype(np.float32)
    f = str(tmp_path / "shared.mrcs")
    with mrcfile.new(f, overwrite=True) as m:
        m.set_data(raw)

    def imp(k, sign, label):
        ex = prj.new_job("Extract", dict(micrographs=mc.id, box=T.BOX, out_apix=T.APIX, box_a_used=T.BOX * T.APIX,
                                         particle_a=20.0, dark=sign < 0, picks=0, imported=True), [mc], label)
        xy = np.stack([300.0 + 50 * np.arange(4), np.full(4, 300.0)], 1)
        uid = particle_uids(prj.movie(mids[k])["fingerprint"], xy)
        prj.write_particles(ex, np.full(4, mids[k]), dict(uid=uid, x_a=xy[:, 0].astype(np.float32),
                                                          y_a=xy[:, 1].astype(np.float32), score=np.ones(4, np.float32),
                                                          slice=np.arange(4) + 4 * k, stack_id=np.zeros(4)),
                            T.BOX, T.APIX, stacks=[f], sign=sign)
        prj.consolidate(ex)
        prj.set_status(ex, "finished", dict(particles=4))
        return ex
    dark, white = imp(0, -1.0, "dark"), imp(1, 1.0, "white")
    want = {**T._images(prj, dark), **T._images(prj, white)}
    j = jobs.new_job(prj, "ParticleSets", {"particles": [str(dark.id), str(white.id)]}, {}, "ref")
    made = {t: len(prj.jobs(t)) for t in ("Extract", "MotionCtf")}
    with pytest.raises(ValueError, match="both contrast signs"):
        jobs.registry()["ParticleSets"].run(prj, j, log=lambda *a: None)
    assert {t: len(prj.jobs(t)) for t in made} == made          # refused before its Extract was made
    j = T.run(prj, dict(particles=[str(dark.id), str(white.id)], stacks="write", dtype="float32"))
    got = T._images(prj, prj.job(j.params["source"]))
    for u, im in want.items():
        np.testing.assert_array_equal(got[u], im)
