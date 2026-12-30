# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Micrograph subset (micsubset.py) on a synthetic project: 40 micrographs with known CTF fits, defocus and drift (one
without a drift value), a Curate job, a Starred job, a picking job (some micrographs with no kept pick, some not picked)
and an Extract of it. Known: each statistics limit (a missing value fails), the picks limits (a micrograph without a row
fails), the random draw (same seed same set, the fraction's size), intersection / union / difference against Python's
sets, the order of the steps, and that the subset gates a picker (jobinputs.apply, pipeline.gate_of / _takes,
ManualPick's micrographs) and an Extract of its picks the same way a Curate job does. CPU, no GPU, a few seconds.

    pytest -q tests/test_micrograph_subset.py
"""
import numpy as np
import pytest

from celeris import curate, jobs
from celeris import micsubset as ms
from celeris import pipeline as pl

M = 40
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import preprocess as pp
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("micsub")
    rng = np.random.default_rng(11)
    prj = Project(str(tmp / "prj"))
    raw = tmp / "raw"
    raw.mkdir()
    files = []
    for i in range(M):
        f = raw / f"mic_{i:03d}.tif"
        f.write_bytes(np.random.default_rng(i).bytes(1024))
        files.append(str(f))
    imp = prj.import_movies(files)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=1.0, bin=1, dose_total=40, figures="none"))
    mv = prj.movies()
    mids = [int(m) for m in mv["id"]]
    stems = dict(zip(mids, mv["stem"]))
    fit = np.round(3.0 + 6.0 * rng.random(M), 2)                    # 3 - 9 A
    dfc = np.round(8000.0 + 20000.0 * rng.random(M))
    drift = np.round(rng.uniform(2, 40, M), 1)
    for i, mid in enumerate(mids):
        p = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        with open(p, "wb") as fh:
            fh.write(b"\0" * 1024)
        meta = dict(exposure_e_a2=40.0) if i == 5 else dict(exposure_e_a2=40.0, motion_path_a=float(drift[i]))
        prj.add_micrograph(mc, mid, p, 1.0, (1000, 1000), pp.CTFFit(dfc[i], dfc[i], 0.0, float(fit[i]), 0.1, {}),
                           meta=meta)
    prj.set_status(mc, "finished", {})
    # a picking job: micrographs 0-29 picked (kept picks = i % 4, so every 4th has none kept), 30-39 not picked
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=60.0), [mc], "sim")
    kept = {}
    for i, mid in enumerate(mids[:30]):
        k = 3
        keep = np.arange(k) < (i % 4)
        prj.add_picks(pk, mid, dict(xy_a=np.stack([100.0 + 80 * np.arange(k), np.full(k, 200.0)], 1),
                                    score=np.linspace(1, 0, k)), keep, 0.0)
        kept[mid] = int(keep.sum())
    prj.set_status(pk, "finished", {})
    # an Extract of micrographs 0-19: i % 3 + 1 particles each
    ex = prj.new_job("Extract", dict(micrographs=mc.id, picks=pk.id, box=8, out_apix=1.0, box_a_used=8.0,
                                     particle_a=60.0, dark=True), [pk], "sim")
    parts = {}
    for i, mid in enumerate(mids[:20]):
        n = i % 3 + 1
        xy = np.stack([100.0 + 80 * np.arange(n), np.full(n, 200.0)], 1)
        prj.add_particles(ex, mid, xy, np.zeros((n, 8, 8), np.float32), 1.0)
        parts[mid] = n
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=sum(parts.values()), box=8))
    # a Curate job (CTF fit better than 6 A) and a Starred job (every 5th micrograph)
    cj = curate.curate_job(prj, mc, curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0,
                                                          drop_failed_ctf=False))
    curate.run_curate(prj, cj, log=Q)
    for mid in mids[::5]:
        prj.star(stems[mid])
    from celeris import starred
    sj = starred.starred_job(prj, mc.id, starred.StarredSettings())
    starred.run_starred(prj, sj, log=Q)
    return dict(prj=prj, mc=mc, pk=pk, ex=ex, cj=prj.job(cj.id), sj=prj.job(sj.id), mids=mids, fit=fit, dfc=dfc,
                drift=drift, kept=kept, parts=parts)


def _run(sim, inputs, label="", **settings):
    """A subset made as the dashboard and the API make one (jobs.new_job -> jobinputs.apply -> make), then run."""
    prj = sim["prj"]
    j = jobs.new_job(prj, "MicrographSubset", inputs, settings, label)
    jobs.registry()["MicrographSubset"].run(prj, j, log=Q)
    j = prj.job(j.id)
    return j, set(ms.set_data(j)["movie_ids"]), prj.summary_of(j)


def _members(sim, j):
    prj = sim["prj"]
    return set(sim["mids"]) - curate.rejected(prj, j, sim["mids"], strict=True)


def test_statistics_limits(sim):
    mids, fit, dfc = sim["mids"], sim["fit"], sim["dfc"]
    j, got, s = _run(sim, {"sets": [sim["mc"].id]}, limits="ctf_fit_a<=5, defocus_a>=12000")
    want = {m for m, f, d in zip(mids, fit, dfc) if f <= 5 and d >= 12000}
    assert got == want and s["set_micrographs"] == len(want) and s["micrographs"] == M
    assert [r["step"] for r in s["steps"]] == ["sets", "limit", "limit"]
    assert s["steps"][1]["kept"] == sum(f <= 5 for f in fit)          # each limit on what the one before kept
    assert s["steps"][2]["kept"] == len(want)
    # a micrograph without the statistic fails the limit, counted and said
    _, got, s = _run(sim, {"sets": [sim["mc"].id]}, limits=("drift_a<=1000",))
    assert got == set(mids) - {mids[5]}
    assert s["steps"][1]["no_value"] == 1 and any("no drift_a value" in w for w in s["warnings"])
    # curate.accepted reads the set
    j2 = sim["prj"].job(j.id)
    inside = next(iter(want))
    out = next(m for m in mids if m not in want)
    assert curate.accepted(sim["prj"], j2, inside) and not curate.accepted(sim["prj"], j2, out)


def test_picks_count(sim):
    kept, parts, mids = sim["kept"], sim["parts"], sim["mids"]
    _, got, s = _run(sim, {"sets": [sim["mc"].id], "picks": sim["pk"].id}, min_picks=1)
    assert got == {m for m, k in kept.items() if k >= 1}                # not picked (30-39) fails too
    assert s["steps"][-1]["no_value"] == 10 and s["picks_job"] == sim["pk"].name
    _, got, _ = _run(sim, {"sets": [sim["mc"].id], "picks": sim["pk"].id}, max_picks=0)
    assert got == {m for m, k in kept.items() if k == 0}                # picked with none kept
    _, got, _ = _run(sim, {"sets": [sim["mc"].id], "picks": sim["pk"].id}, min_picks=1, max_picks=2)
    assert got == {m for m, k in kept.items() if 1 <= k <= 2}
    # an Extract: its particles per micrograph
    _, got, _ = _run(sim, {"sets": [sim["mc"].id], "picks": sim["ex"].id}, min_picks=2)
    assert got == {m for m, n in parts.items() if n >= 2} and all(m in mids for m in got)


def test_random_draw_is_reproducible(sim):
    a = _run(sim, {"sets": [sim["mc"].id]}, random_n=10, seed=3)[1]
    b = _run(sim, {"sets": [sim["mc"].id]}, random_n=10, seed=3)[1]
    c = _run(sim, {"sets": [sim["mc"].id]}, random_n=10, seed=4)[1]
    assert a == b and len(a) == 10 and a != c and a <= set(sim["mids"])
    _, f, s = _run(sim, {"sets": [sim["mc"].id]}, random_fraction=0.25, seed=3)
    assert len(f) == 10 and s["steps"][-1]["step"] == "random"
    # the draw comes last: a limit first, then 5 of what passed
    _, d, s = _run(sim, {"sets": [sim["mc"].id]}, limits=("ctf_fit_a<=6",), random_n=5, seed=1)
    assert len(d) == 5 and all(sim["fit"][sim["mids"].index(m)] <= 6 for m in d)
    assert [r["step"] for r in s["steps"]] == ["sets", "limit", "random"]
    # the function alone: the same ids in another order give the same draw
    ids = list(range(100, 160))
    assert ms.draw(ids, 7, 0.0, 9)[0] == ms.draw(ids[::-1], 7, 0.0, 9)[0]


def test_set_operations(sim):
    prj, mc, cj, sj = sim["prj"], sim["mc"], sim["cj"], sim["sj"]
    cur, star = _members(sim, cj), _members(sim, sj)
    assert 0 < len(cur) < M and len(star) == 8
    _, got, s = _run(sim, {"sets": [cj.id, sj.id]}, operation="intersection")
    assert got == cur & star and s["steps"][0]["per_set"] == {cj.name: len(cur), sj.name: len(star)}
    assert _run(sim, {"sets": [cj.id, sj.id]}, operation="union")[1] == cur | star
    assert _run(sim, {"sets": [cj.id, sj.id]}, operation="difference")[1] == cur - star
    assert _run(sim, {"sets": [mc.id, sj.id]}, operation="difference")[1] == set(sim["mids"]) - star   # all but starred
    # a subset as a set of another subset
    r, rset, _ = _run(sim, {"sets": [mc.id]}, random_n=20, seed=5)
    assert _run(sim, {"sets": [r.id, cj.id]}, operation="intersection")[1] == rset & cur
    assert _run(sim, {"sets": [cj.id, r.id, sj.id]}, operation="difference")[1] == cur - rset - star


def test_refusals(sim, tmp_path):
    prj, mc = sim["prj"], sim["mc"]
    with pytest.raises(ValueError, match="statistic"):
        jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(limits="ctf_fit<5"))
    with pytest.raises(ValueError, match="not a micrograph statistic"):
        jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(limits="bogus_a<=5"))
    with pytest.raises(ValueError, match="picks input"):
        jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(min_picks=1))
    with pytest.raises(ValueError, match="not both"):
        jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(random_n=3, random_fraction=0.5))
    with pytest.raises(ValueError):
        jobs.new_job(prj, "MicrographSubset", {"sets": [sim["pk"].id]}, {})          # a picking job is not a set
    mc2 = prj.new_job("MotionCtf", dict(movies=mc.params.get("movies")), [], "other")
    with pytest.raises(ValueError, match="one Motion & CTF job"):
        ms.subset_job(prj, None, ms.MicrographSubsetSettings(sets=(mc.id, mc2.id)))
    prj.set_status(mc2, "finished", {})
    prj.delete_job(mc2, force=True)


def test_gates_a_picker_and_an_extract_of_its_picks(sim):
    from celeris import manualpick
    from celeris.jobinputs import apply
    prj, mc = sim["prj"], sim["mc"]
    sub, got, _ = _run(sim, {"sets": [mc.id]}, limits=("ctf_fit_a<=6",), random_n=12, seed=2)
    assert len(got) == 12
    reg = {**jobs.registry()}
    from celeris.moviejobs import movie_registry
    reg.update(movie_registry())
    for t in ("Pick", "ManualPick", "DeepPick", "TemplateMatch", "FilamentNet"):
        if t in reg:
            ins, st = apply(prj, reg[t], {"micrographs": sub.id}, {}, reg)
            assert ins["micrographs"] == mc.id and st["curate"] == sub.id, t
    # a Pick with the subset as its curate: the chain takes only the subset's micrographs
    pick = prj.new_job("Pick", dict(micrographs=mc.id, curate=sub.id, diameter_a=60.0), [mc, sub], "gated")
    assert pl.gate_of(prj, [pick]).id == sub.id
    assert set(pl._takes(prj, [pick], sim["mids"], log=None)["ids"]) == got
    # an Extract of that Pick's picks: the gate of its picks job (the Pick has picked, a kept pick on each: an Extract
    # takes only micrographs its picks job has picked and kept picks on - pipeline._takes not_picked / no_picks)
    for m in sim["mids"]:
        prj.add_picks(pick, int(m), dict(xy_a=np.full((1, 2), 100.0), score=np.ones(1), local_std=np.ones(1)),
                      np.ones(1, bool), 0.0)
    ext = prj.new_job("Extract", dict(micrographs=mc.id, picks=pick.id), [pick], "gated")
    assert pl.gate_of(prj, [ext]).id == sub.id
    tk = pl._takes(prj, [ext], sim["mids"], log=None)
    assert set(tk["ids"]) == got and set(tk["out"]["gate"]) == set(sim["mids"]) - got
    # ManualPick shows only those micrographs
    mp = manualpick.manualpick_job(prj, sub.id, manualpick.ManualPickSettings(diameter_a=60.0))
    assert mp.params["curate"] == sub.id and mp.params["micrographs"] == mc.id
    assert set(manualpick.micrographs(prj, mp)["movie_id"].astype(int)) == got
    # the revision a live picker watches changes when the set is written again
    r0 = curate.revision(prj, sub)
    import os
    import time
    p = sub.find("set.json")
    t = time.time() + 5
    os.utime(p, (t, t))
    assert curate.revision(prj, sub) != r0
    for j in (pick, ext, mp):
        prj.set_status(j, "finished", {})
        prj.delete_job(j, force=True)


def test_outputs_and_key(sim):
    j, got, s = _run(sim, {"sets": [sim["mc"].id], "picks": sim["pk"].id}, limits=("ctf_fit_a<=7",), min_picks=1)
    import pandas as pd
    df = pd.read_csv(j.find("subset.csv"))
    assert len(df) == M and set(df.loc[df["in_set"], "movie_id"]) == got and "picks" in df
    assert j.find("subset.png") is not None
    assert jobs.registry()["MicrographSubset"].key(s) == f"{len(got):,} of {M:,} micrographs"


# ------------------------------------------------------------------------------- review findings (each failed before)
def test_seed_and_check_job_say_what_make_says(sim):
    prj, mc = sim["prj"], sim["mc"]
    with pytest.raises(ValueError, match="seed"):                    # (numpy refused it at run time)
        jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(random_n=1, seed=-1))
    for st in (dict(limits="bogus_a<=5"), dict(min_picks=1), dict(random_n=1, seed=-1)):
        r = jobs.check_job(prj, "MicrographSubset", {"sets": [mc.id]}, st)
        assert not r["ok"] and r["error"], st
    assert jobs.check_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(limits="ctf_fit_a<=5"))["ok"]


def test_settings_change_keeps_make_rules(sim):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    j = jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(random_n=3))
    prj.set_status(j, "queued", {})                                  # (as the queue holds it)
    try:
        with pytest.raises(ValueError, match="picks"):
            scheduler.change_settings(prj, j, dict(min_picks=10))        # no picks job: was taken, then skipped
        # another set: the job is made again on it (edit_job: a job-naming setting goes as new inputs, checked as at
        # make) - its inputs, and so its lineage, are the new set's (they stayed mc's when the setting was written in place)
        j2 = scheduler.change_settings(prj, j, dict(sets=[sim["cj"].id]))
        assert j2.id != j.id and [int(x) for x in j2.params["sets"]] == [sim["cj"].id]
        assert sim["cj"].id in j2.inputs and sim["mc"].id not in j2.inputs
        j = j2
        assert scheduler.change_settings(prj, j, dict(random_n=5)).params["random_n"] == 5
    finally:
        prj.set_status(j, "finished", {})
        prj.delete_job(j, force=True)


def test_run_reads_the_sets_motion_job_and_one_universe(sim, monkeypatch):
    prj, mc = sim["prj"], sim["mc"]
    j = jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, {})
    prj.update_params(j, micrographs=sim["pk"].id)                   # (a stale value: an input edited since)
    real = curate.micrograph_table

    def extra(project, m, *a, **k):                                  # a micrograph written between the two reads
        df = real(project, m, *a, **k)
        row = df.iloc[:1].copy()
        row["movie_id"] = 10 ** 6
        import pandas as pd
        return pd.concat([df, row], ignore_index=True)
    monkeypatch.setattr(curate, "micrograph_table", extra)
    jobs.registry()["MicrographSubset"].run(prj, j, log=Q)
    j = prj.job(j.id)
    s = prj.summary_of(j)
    assert j.params["micrographs"] == mc.id and s["micrographs_job"] == mc.name and s["set_micrographs"] == M
    import pandas as pd
    assert len(pd.read_csv(j.find("subset.csv"))) == M


def test_extract_counts_only_committed_micrographs(sim):
    prj = sim["prj"]
    ej = prj.new_job("Extract", dict(micrographs=sim["mc"].id, picks=sim["pk"].id), [sim["pk"]], "nochunks")
    prj.table(ej, "particles").write(dict(uid=np.arange(6, dtype=np.int64)),
                                     np.asarray([sim["mids"][0]] * 6, np.uint32))   # rows, no chunks row yet
    assert ms.pick_counts(prj, ej) == {}
    prj.set_status(ej, "finished", {})
    prj.delete_job(ej, force=True)


def test_figure_populations_and_the_form(sim):
    import pandas as pd
    df = pd.DataFrame(dict(movie_id=[1, 2, 3, 4], ctf_fit_a=[3.0, 4.0, 7.0, 8.0], defocus_a=[1.0, 9.0, 9.0, 9.0]))
    reached = {}
    kept, rec = ms.apply_limits(df, [1, 2, 3, 4], ms.parse_limits(("ctf_fit_a<=5", "defocus_a>=5")), reached)
    assert kept == [2] and reached == {0: {1, 2, 3, 4}, 1: {1, 2}} and [r["kept"] for r in rec] == [2, 1]
    picks = next(i for i in jobs.registry()["MicrographSubset"].inputs if i.name == "picks")
    assert picks.optional and picks.no_default                         # (the form preselected the newest picker)


@pytest.fixture(scope="module")
def second(sim):
    """A second MotionCtf job (3 of the movies) and a finished picker on it."""
    from celeris import preprocess as pp
    prj, mc = sim["prj"], sim["mc"]
    mc2 = prj.new_job("MotionCtf", dict(movies=mc.params.get("movies"), apix=1.0), [], "second")
    for mid in sim["mids"][:3]:
        p = mc2.per_movie("Micrographs", prj.movie(mid), ".mrc")
        with open(p, "wb") as fh:
            fh.write(b"\0" * 1024)
        prj.add_micrograph(mc2, mid, p, 1.0, (1000, 1000), pp.CTFFit(1e4, 1e4, 0.0, 4.0, 0.1, {}), meta={})
    prj.set_status(mc2, "finished", {})
    pk2 = prj.new_job("Pick", dict(micrographs=mc2.id, diameter_a=60.0), [mc2], "second")
    prj.set_status(pk2, "finished", {})
    return prj.job(mc2.id), prj.job(pk2.id)


def test_api_micrographs_of_a_subset_are_its_own(sim, second):
    import celeris as cel
    prj, mc = sim["prj"], sim["mc"]
    mc2, pk2 = second
    s1 = _run(sim, {"sets": [mc.id]}, random_n=20, seed=1)[0]
    s2 = _run(sim, {"sets": [s1.id]})[0]
    outer, got, _ = _run(sim, {"sets": [s2.id], "picks": pk2.id})
    df = cel.open(prj.root).job(outer.id).micrographs()
    assert len(df) == M and set(df.loc[df["accepted"], "movie_id"]) == got
    from celeris import micview
    assert micview._mc_job(prj, outer).id == mc.id and prj.motion_job(outer).id == mc.id   # (previews: the same)


def test_live_gate_made_from_its_picker_is_refused(sim):
    from celeris.livesession import control
    prj, mc, pk = sim["prj"], sim["mc"], sim["pk"]
    sub = _run(sim, {"sets": [mc.id], "picks": pk.id}, min_picks=1)[0]
    d = {"stages": {"motion": {"job": mc.id}, "pick": {"job": pk.id}, "micgate": {"job": None}, "import": {},
                    "extract": {}}}
    assert "was made from" in (control._stage_problem(prj, d, "micgate", sub) or "")
    d["stages"]["pick"]["job"], d["stages"]["micgate"]["job"] = None, sub.id
    assert "was made from" in (control._stage_problem(prj, d, "pick", pk) or "")
    assert control._gate_one(prj, pk, mc, sub) is None                 # (never an input of its own input)
    assert sub.id not in prj.job(pk.id).inputs and not prj.job(pk.id).params.get("curate")


def test_results_card_counts_the_subset(sim):
    from celeris import results_api
    s = dict(micrographs=1000, set_micrographs=10)
    assert results_api._count("micrographs", s, "MicrographSubset") == 10
    assert results_api._count("micrographs", s, "MotionCtf") == 1000


# ------------------------------------------------------------------------------ fixes, set 2 (each failed before)
def _queued(prj, j):
    prj.set_status(j, "queued", {})
    return prj.job(j.id)


def _drop(prj, *js):
    for j in js:
        try:
            j = prj.job(j.id)
            if j.status != "deleted":
                prj.set_status(j, "cancelled", {})
                prj.delete_job(j, force=True)
        except (KeyError, ValueError, LookupError, OSError):    # (already in the Trash)
            pass


def test_new_inputs_keep_the_pickers_on_their_micrographs(sim, second):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    sub = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [mc.id]}, dict(random_n=5)))
    pk = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": sub.id}, dict(diameter_a=60.0)))
    assert pk.params["micrographs"] == mc.id and int(pk.params["curate"]) == sub.id and sub.id in pk.inputs
    try:
        with pytest.raises(ValueError, match="make a new set"):      # (was: the picker judged mc by mc2's set)
            scheduler.change_inputs(prj, sub, {"sets": [str(mc2.id)]})
        assert prj.job(sub.id).status == "queued" and int(prj.job(pk.id).params["curate"]) == sub.id
    finally:
        _drop(prj, pk, sub)


def test_a_set_made_again_on_other_micrographs_is_checked(sim, second):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    two = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id, mc.id]}, {}))
    try:                                             # an intersection of mc2's and mc's micrographs: make's refusal
        with pytest.raises(ValueError, match="more than one Motion & CTF job"):
            scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        assert [int(x) for x in prj.job(two.id).params["sets"]] == [c1.id, mc.id]
        assert prj.job(c1.id).status == "queued"
    finally:
        _drop(prj, two)
    one = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    pk = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": one.id}, dict(diameter_a=60.0)))
    try:                                             # its picker stays on mc: the set may not move to mc2
        with pytest.raises(ValueError, match="make a new set"):
            scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        assert prj.job(one.id).params["micrographs"] == mc.id
    finally:
        _drop(prj, pk, one)
    one = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    c2 = None
    try:                                             # no picker on it: it follows, its micrographs those of mc2
        c2 = scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        one = prj.job(one.id)
        assert [int(x) for x in one.params["sets"]] == [c2.id] and one.params["micrographs"] == mc2.id
    finally:
        _drop(prj, one, *[j for j in (c2, c1) if j is not None])


def test_live_gate_made_from_an_extra_picker(sim, second):
    from celeris.livesession import control
    prj, mc, pk = sim["prj"], sim["mc"], sim["pk"]
    other = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=60.0), [mc], "other")
    prj.set_status(other, "finished", {})
    sub = _run(sim, {"sets": [mc.id], "picks": pk.id}, min_picks=1)[0]
    d = {"stages": {"motion": {"job": mc.id}, "pick": {"job": other.id, "options": {"also": [pk.id]}},
                    "micgate": {"job": None}, "import": {}, "extract": {}}}
    assert "was made from" in (control._stage_problem(prj, d, "micgate", sub) or "")
    d["stages"]["pick"]["options"] = {}
    d["stages"]["micgate"]["job"] = sub.id
    with pytest.raises(ValueError, match="was made from"):
        control._check_also(prj, d, [pk.id])


def test_ice_from_the_micrographs_read_and_an_empty_universe(sim, monkeypatch):
    prj, mc = sim["prj"], sim["mc"]
    seen = {}
    real = curate.micrograph_table

    def spy(project, m, movies=None, job_ice=True):
        seen.update(movies=None if movies is None else list(movies), job_ice=job_ice)
        return real(project, m, movies, job_ice)
    monkeypatch.setattr(curate, "micrograph_table", spy)
    _run(sim, {"sets": [mc.id]}, limits="ice_a<=1000")
    assert seen["movies"] is not None and sorted(seen["movies"]) == sorted(sim["mids"]) and seen["job_ice"] is False
    empty = prj.new_job("MotionCtf", dict(movies=mc.params.get("movies"), apix=1.0), [], "empty")
    prj.set_status(empty, "finished", {})
    j, got, s = _run(sim, {"sets": [empty.id]}, limits="ctf_fit_a<=5, drift_a<=20")
    assert got == set() and [r["step"] for r in s["steps"]] == ["sets", "limit", "limit"]
    import pandas as pd
    assert j.find("subset.png") and len(pd.read_csv(j.find("subset.csv"))) == 0    # (round 3: neither was written)


def test_overview_report_and_stage(sim):
    from celeris import e2e
    assert e2e.depth("MicrographSubset") == 0 and e2e.STAGE_OF["MicrographSubset"] == e2e.STAGE_OF["MotionCtf"]
    J = lambda i, t, ins=(): dict(id=i, name=f"{i:03d}_{t.lower()}", type=t, label="", status="finished",  # noqa: E731
                                  inputs=list(ins), params={})
    rows = [J(1, "Import"), J(2, "MotionCtf", [1]), J(3, "MicrographSubset", [2]), J(4, "Pick", [2, 3]),
            J(5, "Extract", [4])]
    summ = {1: dict(movies=1000), 2: dict(micrographs=1000), 3: dict(micrographs=1000, set_micrographs=10),
            4: dict(picks=500), 5: dict(particles=400)}
    d = e2e.home_overview(rows, summ, target=5)
    assert next(c for c in d["stages"] if c["key"] == "mic")["value"] == 10
    o = e2e.overview(rows, summ, target=5)
    r3 = next(r for r in o["route"] if r["type"] == "MicrographSubset")
    assert r3["came"] == 1000 and r3["out"] == 10


# ------------------------------------------------------------------------------ fixes, set 3 (each failed before)
def test_nested_subsets_and_a_motion_job_made_again(sim, second):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    s1 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    s2 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s1.id]}, dict(random_n=3)))
    pk = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": s2.id}, dict(diameter_a=60.0)))
    try:                                             # Curate -> S1 -> S2 -> Pick: the picker would stay on mc
        with pytest.raises(ValueError, match="make a new set"):
            scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        assert prj.job(c1.id).status == "queued" and prj.job(s1.id).params["micrographs"] == mc.id
    finally:
        _drop(prj, pk, s2, s1, c1)
    # a MotionCtf job made again (its plans as change_inputs makes them, m1 -> mc2's number): the queued Curate on it,
    # the subset of both and its picker all follow it (the subset was refused: m1's replacement beside the Curate on m1)
    m1 = _queued(prj, prj.new_job("MotionCtf", dict(movies=mc.params.get("movies"), apix=1.0), [], "again"))
    c1 = _queued(prj, curate.curate_job(prj, m1, st))
    both = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [m1.id, c1.id]}, {}))
    pk = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": both.id}, dict(diameter_a=60.0)))
    try:
        assert scheduler._set_moves(prj, prj.job(m1.id), mc2) == {}    # (nothing refused, nothing to move)
        got = {k.id: scheduler._repoint_plan(prj, prj.job(k.id), m1.id, mc2.id)[2] for k in (c1, both, pk)}
        assert got[c1.id]["micrographs"] == mc2.id and got[pk.id]["micrographs"] == mc2.id
        assert got[both.id]["micrographs"] == mc2.id and [int(x) for x in got[both.id]["sets"]] == [mc2.id, c1.id]
    finally:
        _drop(prj, pk, both, c1, m1)


def test_counts_follow_the_last_set_not_the_highest_number(sim):
    from celeris import e2e
    J = lambda i, t, ins=(): dict(id=i, name=f"{i:03d}_{t.lower()}", type=t, label="", status="finished",  # noqa: E731
                                  inputs=list(ins), params={})
    rows = [J(1, "Import"), J(2, "MotionCtf", [1]), J(9, "MicrographSubset", [2]), J(4, "MicrographSubset", [9]),
            J(5, "Pick", [2, 4]), J(6, "Extract", [5])]   # (9: an inner set made again, after the outer one)
    summ = {1: dict(movies=1000), 2: dict(micrographs=1000), 9: dict(micrographs=1000, set_micrographs=800),
            4: dict(micrographs=1000, set_micrographs=10), 5: dict(picks=500), 6: dict(particles=400)}
    d = e2e.home_overview(rows, summ, target=6)
    assert next(c for c in d["stages"] if c["key"] == "mic")["value"] == 10


# ------------------------------------------------------------------------------ fixes, set 4 (each failed before)
def test_followers_at_any_depth_branches_and_a_path_parameter(sim, second):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    s1 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    s2 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, dict(random_n=3)))
    s3 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s1.id, s2.id]}, {}))
    s4 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s3.id]}, {}))
    imp = _queued(prj, prj.new_job("ImportMicrographs", dict(micrographs="/nowhere/*.mrc"), [], "paths"))
    c2 = pk = None
    try:                                             # two branches of one Curate, joined, then one more subset
        c2 = scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        for k in (s1, s2, s3, s4):
            assert prj.job(k.id).params["micrographs"] == mc2.id, k.name
        pk = jobs.new_job(prj, "Pick", {"micrographs": s4.id}, dict(diameter_a=60.0))
        assert pk.params["micrographs"] == mc2.id    # (a picker made on the deepest one now: on mc2)
    finally:
        _drop(prj, *[j for j in (pk, s4, s3, s2, s1, imp, c2, c1) if j is not None])


# ------------------------------------------------------------------------------ fixes, set 5 (each failed before)
def test_a_join_with_a_set_made_later_and_a_picker_queued_meanwhile(sim, second, monkeypatch):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    s1 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    s2 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, dict(random_n=3)))
    s3 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s1.id, s2.id]}, {}))
    made = [c1, s1, s2, s3]
    try:                                             # S2 made again on S1: its number is above the join's
        s2b = scheduler.change_inputs(prj, s2, {"sets": [str(s1.id)]})
        made.append(s2b)
        assert s2b.id > s3.id and [int(x) for x in prj.job(s3.id).params["sets"]] == [s1.id, s2b.id]
        c2 = scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        made.append(c2)
        for k in (s1, s2b, s3):
            assert prj.job(k.id).params["micrographs"] == mc2.id, k.name
    finally:
        _drop(prj, *made[::-1])
    # a picker queued on the Curate job while it is made again (another tab): never left on mc with mc2's set
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    made = [c1]
    real = scheduler._unqueue

    def meanwhile(project, job, why):
        if job.id == c1.id and len(made) == 1:
            made.append(_queued(project, jobs.new_job(project, "Pick", {"micrographs": c1.id}, dict(diameter_a=60.0))))
        return real(project, job, why)
    monkeypatch.setattr(scheduler, "_unqueue", meanwhile)
    try:
        c2 = scheduler.change_inputs(prj, c1, {"micrographs": mc2.id})
        made.append(c2)
        pk = prj.job(made[1].id)
        assert not (str(pk.params.get("curate")) == str(c2.id) and pk.params["micrographs"] == mc.id)
    finally:
        _drop(prj, *made[::-1])


# ------------------------------------------------------------------------------ fixes, set 6 (each failed before)
def test_a_picker_queued_after_the_second_check_and_a_set_left_empty(sim, second, monkeypatch):
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    made = [c1]
    real = scheduler._set_moves
    calls = []

    def late(project, old, new):                     # the picker comes after the second computation
        out = real(project, old, new)
        calls.append(1)
        if len(calls) == 2:
            made.append(_queued(project, jobs.new_job(project, "Pick", {"micrographs": c1.id}, dict(diameter_a=60.0))))
        return out
    monkeypatch.setattr(scheduler, "_set_moves", late)
    try:
        made.append(scheduler.change_inputs(prj, c1, {"micrographs": mc2.id}))
        pk = prj.job(made[1].id)
        assert pk.type == "Pick" and not (str(pk.params.get("curate")) == str(made[-1].id)
                                          and pk.params["micrographs"] == mc.id)
    finally:
        monkeypatch.setattr(scheduler, "_set_moves", real)
        _drop(prj, *made[::-1])
    # a set made again with no micrographs: a subset combining it with a MotionCtf job is refused
    from celeris import starred
    s0 = _queued(prj, starred.starred_job(prj, mc.id, starred.StarredSettings()))
    sub = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s0.id, mc.id]}, {}))
    none = prj.new_job("Starred", dict(micrographs=0), [], "none")
    try:
        with pytest.raises(ValueError, match="no micrographs"):
            scheduler._set_moves(prj, prj.job(s0.id), none)
    finally:
        _drop(prj, sub, none, s0)


# ------------------------------------------------------------------------------ fixes, set 7 (each failed before)
def test_a_set_made_again_empty_and_a_join_queued_meanwhile(sim):
    from celeris import scheduler, starred
    prj, mc = sim["prj"], sim["mc"]
    s0 = _queued(prj, starred.starred_job(prj, mc.id, starred.StarredSettings()))
    pk = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": s0.id}, dict(diameter_a=60.0)))
    none = prj.new_job("Starred", dict(micrographs=0), [], "none")
    sub = None
    try:
        assert int(pk.params["curate"]) == s0.id and pk.params["micrographs"] == mc.id
        with pytest.raises(ValueError, match="no micrographs"):          # a picker on it (the plan of each job)
            scheduler._repoint_plan(prj, prj.job(pk.id), s0.id, none.id)
        with pytest.raises(ValueError, match="no micrographs"):          # ... and the change's own computation
            scheduler._set_moves(prj, prj.job(s0.id), none)
        sub = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [s0.id, mc.id]}, {}))
        with pytest.raises(ValueError, match="make a new set"):          # a join queued after it: its own plan
            scheduler._repoint_plan(prj, prj.job(sub.id), s0.id, none.id)
    finally:
        _drop(prj, *[j for j in (sub, pk, none, s0) if j is not None])


# ---------------------------------------------- a job queued on a follower while the change is written (failed before)
def test_a_picker_queued_on_a_follower_during_the_write(sim, second, monkeypatch):
    import threading
    from celeris import scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    s1 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    made, box = [c1, s1], {}
    real = scheduler._repoint_apply

    def other_tab():                                 # another process queues a picker on the follower
        try:
            box["pk"] = _queued(prj, jobs.new_job(prj, "Pick", {"micrographs": s1.id}, dict(diameter_a=60.0)))
        except Exception as e:                       # noqa: BLE001 - (the catalog busy: nothing made)
            box["error"] = e

    def window(project, plans, **k):                 # between the second check and the write
        if not box:
            t = box["t"] = threading.Thread(target=other_tab)
            t.start()
            t.join(3.0)
            box["blocked"] = t.is_alive()            # (the write lock held from the check to the write)
        return real(project, plans, **k)
    monkeypatch.setattr(scheduler, "_repoint_apply", window)
    try:
        made.append(scheduler.change_inputs(prj, c1, {"micrographs": mc2.id}))
        box["t"].join(60)
        assert box["blocked"]
        assert prj.job(s1.id).params["micrographs"] == mc2.id
        if "pk" in box:                              # made from its read before the write: refused when it runs
            pk = prj.job(box["pk"].id)
            made.append(pk)
            if pk.params["micrographs"] != mc2.id:
                with pytest.raises(ValueError, match="make .* again"):
                    pl._takes(prj, [pk], sim["mids"][:3], log=Q, write=True)
    finally:
        _drop(prj, *made[::-1])


def test_a_picker_and_its_set_on_two_motion_jobs_is_refused_when_it_runs(sim, second):
    prj, mc = sim["prj"], sim["mc"]
    mc2, pk2 = second
    sub = _run(sim, {"sets": [mc.id]}, random_n=5)[0]
    pk = prj.new_job("Pick", dict(micrographs=mc2.id, diameter_a=60.0, curate=sub.id), [mc2, sub], "stale")
    ok = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=60.0, curate=sub.id), [mc, sub], "fine")
    try:
        assert "make" in pl.gate_mismatch(prj, [pk], sub) and pl.gate_mismatch(prj, [ok], sub) == ""
        with pytest.raises(ValueError, match="make .* again"):
            pl._takes(prj, [pk], sim["mids"][:3], log=Q, write=True)
        pl._takes(prj, [pk], sim["mids"][:3], log=Q, write=False)     # (a look from outside: no refusal)
    finally:
        _drop(prj, pk, ok)


def test_the_write_lock_check_without_a_transaction_and_every_picker_refuses_a_stale_set(sim, second, monkeypatch):
    import contextlib
    import threading
    from celeris import deeppick, manualpick, scheduler
    prj, mc = sim["prj"], sim["mc"]
    mc2, _ = second
    st = curate.CurateSettings(mode="auto", max_ctf_fit_a=6.0, max_defocus_a=0.0, drop_failed_ctf=False)
    c1 = _queued(prj, curate.curate_job(prj, mc, st))
    s1 = _queued(prj, jobs.new_job(prj, "MicrographSubset", {"sets": [c1.id]}, {}))
    made, box = [c1, s1], {}
    real = scheduler._repoint_apply

    def window(project, plans, **k):                 # transaction() could not hold a connection: a picker on the
        if not box:                                  # follower is queued in full before the write
            t = threading.Thread(target=lambda: box.update(pk=_queued(prj, jobs.new_job(
                prj, "Pick", {"micrographs": s1.id}, dict(diameter_a=60.0)))))
            t.start()
            t.join(60)
        return real(project, plans, **k)
    monkeypatch.setattr(prj, "transaction", contextlib.nullcontext)
    monkeypatch.setattr(scheduler, "_repoint_apply", window)
    try:
        made.append(scheduler.change_inputs(prj, c1, {"micrographs": mc2.id}))
        made.append(box["pk"])
        pk, s1n = prj.job(box["pk"].id), prj.job(s1.id)
        assert pk.params["micrographs"] == s1n.params["micrographs"] == mc.id   # (refused under the lock: not moved)
    finally:
        monkeypatch.setattr(scheduler, "_repoint_apply", real)
        _drop(prj, *made[::-1])
    # a stale set (its micrographs another MotionCtf job's): DeepPick / FilamentNet / TemplateMatch (LiveGate) and
    # ManualPick refuse it as the chain's _takes does
    sub = _run(sim, {"sets": [mc.id]}, random_n=5)[0]
    dp = prj.new_job("DeepPick", dict(micrographs=mc2.id, curate=sub.id), [mc2, sub], "stale")
    mp = prj.new_job("ManualPick", dict(micrographs=mc2.id, curate=sub.id), [mc2, sub], "stale")
    try:
        with pytest.raises(ValueError, match="make .* again"):
            deeppick.LiveGate(prj, dp, log=Q)
        with pytest.raises(ValueError, match="make .* again"):
            manualpick.micrographs(prj, mp)
    finally:
        _drop(prj, dp, mp)
