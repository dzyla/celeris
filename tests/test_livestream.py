# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running stream of a Live session given new settings (livestream.py; CPU, instant): what Save asks and its
default, new items from now on (the same job, a revision recorded), every item again (a catch-up job, then one switch
of the stage and the pickers after it). On the stand-in chain of test_live_control.

    pytest -q tests/test_livestream.py
"""
import numpy as np
import pytest

from celeris import livequota, livesession as L, livestream as S
from test_live_control import _session


def test_what_save_asks_and_its_default(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    pv = S.preview(p, "motion", dict(dose_total=50))
    assert pv["ask"] and pv["default"] == "again" and list(pv["changed"]) == ["dose_total"]
    assert pv["done"] == 3 and pv["cost"]["items"] == 3 and not pv["cost"]["measured"] and pv["noun"] == "movie"
    assert "old and new micrographs would not match" in pv["why"]
    pv = S.preview(p, "motion", dict(ctf_res_hi_a=3.3))
    assert pv["ask"] and pv["default"] == "new" and "stay usable" in pv["why"]
    pv = S.preview(p, "pick", dict(threshold=0.5))
    assert not pv["ask"] and pv["recut"]                                   # (cut again from stored scores)
    assert S.preview(p, "motion", dict(dose_total=40))["changed"] == {}
    with pytest.raises(ValueError, match="round job"):
        S.preview(p, "class2d", {})
    with pytest.raises(ValueError):
        S.apply(p, "motion", dict(dose_total=50), "sometimes")


def test_new_items_from_now_on(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    out = S.apply(p, "motion", dict(ctf_res_hi_a=3.3), "new")
    j = p.job(mc.id)
    assert out["applied"] == "new" and float(j.params["ctf_res_hi_a"]) == 3.3
    assert j.params["live_revisions"][0]["at"] == 3 and "ctf_res_hi_a" in j.params["live_revisions"][0]["changed"]
    assert any("from movie 4 on" in e["text"] for e in L.load(p)["events"])
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert row["revisions"][-1]["at"] == 3
    p.set_params(j, live_restart=True)                                     # the session's own stop: not the user's
    p.set_status(j, "cancelled", dict(error="stopped by the user"))
    assert not L._user_stopped(p, p.job(mc.id), L.load(p)["stages"]["motion"])


def test_every_item_again_then_one_switch(tmp_path):
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    extra = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), "second")
    L.set_stage(p, "pick", options=dict(also=[extra.id]))
    out = S.apply(p, "motion", dict(dose_total=50), "again")
    c = p.job(out["catchup"])
    assert c.type == "MotionCtf" and float(c.params["dose_total"]) == 50 and c.params["live_catchup_of"] == mc.id
    assert c.params.get("live") and L.load(p)["stages"]["motion"]["catchup"] == c.id
    assert c.id in livequota.stage_job_ids(p)                              # (counts for the session's GPU quota)
    L.tick(p)                                                              # nothing done yet: the old job stays
    d = L.load(p)
    assert d["stages"]["motion"]["job"] == mc.id and d["stages"]["motion"]["catchup_left"] == 3
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert row["catchup"]["id"] == c.id and row["catchup"]["left"] == 3
    pv = S.preview(p, "motion", dict(dose_total=45))                       # one change at a time: a second one is
    assert pv["busy"] and c.name in pv["busy"]                             # refused while the first is caught up
    with pytest.raises(ValueError, match="not now"):
        S.apply(p, "motion", dict(dose_total=45), "again")
    for m in p.movies()["id"]:                                             # it has made every micrograph
        path = c.per_movie("Micrographs", p.movie(int(m)), ".mrc")
        p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
        p.add_micrograph(c, int(m), path, 1.0, (64, 64))
    did = L.tick(p)
    d = L.load(p)
    assert d["stages"]["motion"]["job"] == c.id and not d["stages"]["motion"].get("catchup"), did
    assert d["stages"]["motion"]["switched"]["old"] == mc.id
    pk2 = p.job(int(d["stages"]["pick"]["job"]))
    assert pk2.id != pk.id and pk2.type == "Pick" and int(pk2.params["micrographs"]) == c.id   # picking again on it
    assert float(pk2.params["diameter_a"]) == 150.0
    also = [int(x) for x in d["stages"]["pick"]["options"]["also"]]                # the extra picker too, once
    assert len(also) == 1 and also[0] != extra.id and int(p.job(also[0]).params["micrographs"]) == c.id
    assert any("has caught up" in t for t in did), did


def test_a_catch_up_job_that_failed_leaves_the_stage_its_job(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c = p.job(S.apply(p, "extract", dict(particle_a=200.0), "again")["catchup"])
    assert c.type == "Extract" and int(c.params["picks"]) == pk.id
    p.set_status(c, "failed", dict(error="out of memory"))
    did = L.tick(p)
    d = L.load(p)
    assert d["stages"]["extract"]["job"] == ex.id and not d["stages"]["extract"].get("catchup")
    assert any("before it had caught up" in t for t in did), did


def test_a_running_job_takes_new_settings_after_it_has_stopped(tmp_path, monkeypatch):
    """Written while its process runs, the settings could be written back by it: they wait (live_new_settings) until
    the session queues it again, and the revision is counted then."""
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(mc.id), "running")
    monkeypatch.setattr(L.jobs, "_local", lambda j: True)
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j: stopped.append(j.id))
    out = S.apply(p, "motion", dict(ctf_res_hi_a=3.3), "new")
    j = p.job(mc.id)
    assert out["restarted"] and stopped == [mc.id] and j.params["live_restart"]
    assert float(j.params["ctf_res_hi_a"]) != 3.3 and j.params["live_new_settings"]["values"] == {"ctf_res_hi_a": 3.3}
    p.update_params(j, ctf_res_hi_a=j.params["ctf_res_hi_a"])            # (its process writes its own params back)
    p.set_status(p.job(mc.id), "cancelled", dict(error="stopped by the user"))
    rev = S.take_new_settings(p, p.job(mc.id))
    j = p.job(mc.id)
    assert rev["at"] == 3 and float(j.params["ctf_res_hi_a"]) == 3.3 and "live_new_settings" not in j.params
    assert j.params["live_revisions"][-1]["at"] == 3


def test_a_new_box_is_every_item_again_only(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    pv = S.preview(p, "extract", dict(particle_a=210.0))
    assert pv["no_new"] and pv["default"] == "again"
    with pytest.raises(ValueError, match="geometry"):
        S.apply(p, "extract", dict(particle_a=210.0), "new")


def test_stop_takes_the_catch_up_job_and_a_replaced_stage_job_drops_it(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c = p.job(S.apply(p, "extract", dict(particle_a=210.0), "again")["catchup"])
    L.set_stage(p, "extract", state="stopped")
    assert not L.load(p)["stages"]["extract"].get("catchup") and p.job(c.id).status == "cancelled"
    L.set_stage(p, "extract", state="running")
    c2 = p.job(S.apply(p, "extract", dict(particle_a=220.0), "again")["catchup"])
    other = L._make(p, "Extract", p.job(ex.id), {}, picks=pk.id)            # the stage given another job meanwhile
    d = L.load(p)
    d["stages"]["extract"]["job"] = other.id
    L.save(p, d)
    did = L.tick(p)
    assert not L.load(p)["stages"]["extract"].get("catchup") and p.job(c2.id).status == "cancelled", did
    assert any("which it was not made to replace" in t for t in did), did


def test_a_second_change_before_the_stop_keeps_the_first(tmp_path, monkeypatch):
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(mc.id), "running")
    monkeypatch.setattr(L.jobs, "_local", lambda j: True)
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j: (stopped.append(j.id),   # (a shared chain's job:
                                                                project.set_params(j, live_stop=True)))  # live_stop)
    S.apply(p, "motion", dict(ctf_res_hi_a=3.3), "new")
    S.apply(p, "motion", dict(ctf_res_lo_a=25.0), "new")
    pend = p.job(mc.id).params["live_new_settings"]
    assert pend["values"] == {"ctf_res_hi_a": 3.3, "ctf_res_lo_a": 25.0} and stopped == [mc.id]
    assert set(pend["changed"]) == {"ctf_res_hi_a", "ctf_res_lo_a"}



def test_a_pending_change_set_back_and_play_keeping_the_stop(tmp_path, monkeypatch):
    """A change waiting for the job to stop is what it would run with: set back to the value it runs with, nothing is
    waiting any more; ▶ meanwhile does not take back the stop that makes it take a change; a stop taken back before
    (live_stop cleared) is asked again by the next change."""
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(mc.id), "running")
    monkeypatch.setattr(L.jobs, "_local", lambda j: True)
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda project, j: (stopped.append(j.id),
                                                                project.set_params(j, live_stop=True)))
    was = float(p.job(mc.id).params["ctf_res_hi_a"])
    S.apply(p, "motion", dict(ctf_res_hi_a=3.3), "new")
    L.set_stage(p, "motion", state="running")
    assert p.job(mc.id).params.get("live_stop")             # (▶: the stop for the new settings stands)
    out = S.apply(p, "motion", dict(ctf_res_hi_a=was), "new")
    assert out["changed"] == {"ctf_res_hi_a": [3.3, was]}
    assert p.job(mc.id).params["live_new_settings"]["changed"] == {}
    assert S.take_new_settings(p, p.job(mc.id)) is None and not p.job(mc.id).params.get("live_revisions")
    p.set_params(p.job(mc.id), live_stop=False)
    S.apply(p, "motion", dict(ctf_res_hi_a=3.1), "new")
    S.apply(p, "motion", dict(ctf_res_lo_a=24.0), "new")
    assert stopped == [mc.id, mc.id]                       # (asked again once, then stopping: not again)


def test_a_catch_up_asked_during_a_tick_is_not_cleared_by_it(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "motion", options={})
    with L._locked(p):
        d = L.load(p)
        d["stages"]["motion"]["catchup"] = 111
        L.save(p, d)
    t = L.ticker._Tick(p, print)
    with L._locked(p):                                      # (a settings change asks another catch-up meanwhile)
        d = L.load(p)
        d["stages"]["motion"]["catchup"] = 222
        L.save(p, d)
    t.set("motion", catchup=None, catchup_left=None, catchup_need=None)
    t.flush()
    assert L.load(p)["stages"]["motion"]["catchup"] == 222



def test_a_tuple_setting_and_a_recut_against_a_pending_change(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    j = p.job(ex.id)
    now = list(L._spec(j.type).settings.__dataclass_fields__["export"].default or ())
    assert S.changed(p, j, dict(export=now)) == {}            # (a list for a tuple setting: no change)
    p.set_params(j, live_new_settings=dict(values=dict(max_std=2.0, figures="none"),
                                            changed=dict(max_std=[3.0, 2.0], figures=["all", "none"])))
    S._unpend(p, p.job(j.id), ["max_std"])
    assert p.job(j.id).params["live_new_settings"]["values"] == {"figures": "none"}
    S._unpend(p, p.job(j.id), ["figures"])
    assert not p.job(j.id).params.get("live_new_settings")
    p.set_params(j, live_new_settings=dict(values=dict(figures="all"), changed={}))
    assert S.take_new_settings(p, p.job(j.id)) is None and not p.job(j.id).params.get("live_new_settings")



def test_whole_numbers_and_lists_compare_as_stored():
    assert S._same(1, 1.0) and S._same((1, 2.0), [1.0, 2]) and not S._same(1, 1.5)
    assert not S._same(True, 1) and S._same("a", "a") and not S._same([1], [1, 2])


def test_templates_set_to_another_job_is_every_item_again_only(tmp_path):
    """A setting pointed at another job is a change of the stream job's inputs (scheduler.moved_between, edit_job's
    rule): only every item again (a new job, checked as at make); a number no job has counts too - no check of its
    own refuses it, and a missing job does not pass as "no job" both before and after."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for v in (str(mc.id), "999"):
        pv = S.preview(p, "pick", dict(templates=v))
        assert pv["no_new"] and "templates set to another job" in pv["no_new"] and pv["default"] == "again"
        with pytest.raises(ValueError, match="templates set to another job"):
            S.apply(p, "pick", dict(templates=v), "new")
        assert p.job(pk.id).params.get("templates") in (None, "", 0, "0")


def _catchup_maker(monkeypatch, made):
    """livesession._make standing in for the queue: the inputs it was given recorded, a job of them made (a
    TemplateMatch / DeepPick maker reads its template's map / network, which the stand-in chain does not have)."""
    def fake(project, type_, template, overrides, /, lane=None, params=None, **inputs):
        made.append(inputs)
        ins = {k: v for k, v in inputs.items() if v is not None}
        kept = {k: v for k, v in template.params.items() if k not in inputs}    # (an input left out is not taken)
        return project.new_job(type_, {**kept, **(overrides or {}), **(params or {}), **ins},
                               [project.job(int(v)) for v in ins.values()], "again")
    from celeris.livesession import jobs as live_jobs
    monkeypatch.setattr(live_jobs, "_make", fake)


def test_every_item_again_takes_a_new_template_job(tmp_path, monkeypatch):
    """TemplateMatch's template is a setting and an input, and the job maker lets the input win: the catch-up job is
    made on the template asked for (not the stage job's), and the tick keeps it although its template differs from
    the stage job's."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    a, b = (p.new_job("ImportMap", {}, [], x) for x in ("a", "b"))
    tm = p.new_job("TemplateMatch", dict(micrographs=mc.id, template=a.id, diameter_a=150.0, figures="none"), [mc, a],
                   "tm")
    p.set_status(p.job(tm.id), "finished", {})
    L.set_stage(p, "pick", job=tm.id, state="running")
    made = []
    _catchup_maker(monkeypatch, made)
    out = S.apply(p, "pick", dict(template=b.id), "again")
    assert int(made[0]["template"]) == b.id and int(made[0]["micrographs"]) == mc.id
    c = p.job(out["catchup"])
    assert int(c.params["template"]) == b.id and int(c.params["live_catchup_inputs"]["template"]) == a.id
    L.tick(p)
    assert int(L.load(p)["stages"]["pick"]["catchup"]) == c.id               # (not retired as "not made to replace")
    p.set_params(p.job(tm.id), template=999)                                 # the stage job's template changed since:
    L.tick(p)                                                                # this catch-up is out of date
    assert not L.load(p)["stages"]["pick"].get("catchup")


def test_every_item_again_with_a_trained_network_leaves_the_positives_out(tmp_path, monkeypatch):
    """A DeepPick stage trained from good particles set to pick with another job's network: the catch-up job is made
    without the positives (deeppick_job refuses both together)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    net = p.new_job("DeepPick", dict(micrographs=mc.id), [mc], "net")
    dp = p.new_job("DeepPick", dict(micrographs=mc.id, positives=ex.id, diameter_a=150.0, figures="none"), [mc, ex],
                   "dp")
    p.set_status(p.job(dp.id), "finished", {})
    L.set_stage(p, "pick", job=dp.id, state="running")
    made = []
    _catchup_maker(monkeypatch, made)
    out = S.apply(p, "pick", dict(network=net.id), "again")
    assert made[0]["positives"] is None and int(made[0]["micrographs"]) == mc.id
    assert not p.job(out["catchup"]).params.get("positives")
    L.tick(p)
    assert int(L.load(p)["stages"]["pick"]["catchup"]) == out["catchup"]


def test_a_threshold_change_during_a_catch_up_reaches_the_catch_up_job(tmp_path):
    """A picker's threshold or limits changed while a catch-up job does every micrograph again - on Save or on the Live
    pick card (set_pick_limits) - reach the catch-up job too, or the stage would pick with the old ones after the
    switch; only the values changed: the catch-up's own others stay."""
    from celeris import pickthreshold as pt
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    out = S.apply(p, "pick", dict(diameter_a=160.0, threshold=0.7), "again")
    c = p.job(out["catchup"])
    assert pt.values(c)["threshold"] == 0.7 and pt.values(p.job(pk.id))["threshold"] != 0.7
    L.set_pick_limits(p, max_std=1.5)                                       # the Live card: a limit alone
    assert pt.values(p.job(c.id))["max_std"] == 1.5 and pt.values(p.job(pk.id))["max_std"] == 1.5
    assert pt.values(p.job(c.id))["threshold"] == 0.7                       # (its own threshold kept)
    r = S.apply(p, "pick", dict(threshold=0.5), "new")
    assert r["applied"] == "recut" and pt.values(p.job(pk.id))["threshold"] == 0.5
    assert pt.values(p.job(c.id))["threshold"] == 0.5
    p.set_params(p.job(c.id), run_device="cluster")                        # a catch-up running on a cluster lane:
    p.set_status(p.job(c.id), "running", {})                                # refused before anything is written
    with pytest.raises(ValueError, match="not now"):
        S.apply(p, "pick", dict(threshold=0.4), "new")
    with pytest.raises(ValueError, match="not now"):
        L.set_pick_limits(p, threshold=0.4)
    assert pt.values(p.job(pk.id))["threshold"] == 0.5


def _caught_up(p, c):
    for m in p.movies()["id"]:
        path = c.per_movie("Micrographs", p.movie(int(m)), ".mrc")
        p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
        p.add_micrograph(c, int(m), path, 1.0, (64, 64))


@pytest.mark.parametrize("press", ["paused", "stopped"])
def test_a_press_during_the_switching_tick_leaves_the_switch_whole(tmp_path, monkeypatch, press):
    """Pause / Stop pressed after the tick read live.json, in the tick that switches: the old motion job was retired
    and the stage given the catch-up job, then the press was found and the rest skipped - the picker stayed on the old
    job's micrographs for good. Now the switch is not started; after ▶ it is made whole."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c = p.job(S.apply(p, "motion", dict(dose_total=50), "again")["catchup"])
    L.tick(p)
    _caught_up(p, c)
    real, fired = S._done, []

    def done(project, j):                            # (in livestream.tick, after its read of live.json)
        if not fired:
            fired.append(1)
            L.set_stage(project, "motion", state=press)
        return real(project, j)
    monkeypatch.setattr(S, "_done", done)
    L.tick(p)
    monkeypatch.setattr(S, "_done", real)
    assert fired
    assert not p.job(mc.id).params.get("live_replaced")
    assert int(L.load(p)["stages"]["motion"]["job"]) == mc.id          # the switch was not begun
    if press == "paused":                            # (a stopped stage's catch-up job is stopped with it: no switch)
        L.set_stage(p, "motion", state="running")
        for _ in range(3):
            L.tick(p)
        d = L.load(p)["stages"]
        assert int(d["motion"]["job"]) == c.id
        assert int(p.job(int(d["pick"]["job"])).params["micrographs"]) == c.id   # the picker follows the new job


def test_a_switch_leaves_no_picker_queued_under_a_stopped_pick_stage(tmp_path):
    """The Pick stage stopped, the motion catch-up then catches up: the picker made again on the new micrographs was
    left queued and live - the queue started it and the stopped stage ran again."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "pick", state="stopped")
    c = p.job(S.apply(p, "motion", dict(dose_total=50), "again")["catchup"])
    L.tick(p)
    _caught_up(p, c)
    L.tick(p)
    k = L.load(p)["stages"]["pick"]
    n = p.job(int(k["job"]))
    assert k["state"] == "stopped" and n.id != pk.id and int(n.params["micrographs"]) == c.id
    assert n.status == "cancelled"                   # made, not queued: ▶ starts it


def test_a_job_the_queue_starts_while_it_is_retired_is_stopped(tmp_path, monkeypatch):
    """A former stage job read as queued, started by the queue before its cancel: the cancel's refusal was dropped and
    the job ran on beside its successor with nobody managing it. Now it is stopped as the running job it is."""
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    j = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"), "former")
    real, stopped = scheduler.cancel, []

    def cancel(project, job):                        # (the queue claims it between _retire's read and the cancel)
        project.set_status(project.job(job.id), "running", pid=12345)
        return real(project, job)
    monkeypatch.setattr(scheduler, "cancel", cancel)
    monkeypatch.setattr(scheduler, "stop", lambda project, job, grace=15.0: stopped.append(project.job(job).id))
    assert L._retire(p, j.id, any_job=True) is None
    assert stopped == [j.id] and p.job(j.id).params.get("live_replaced")


def test_a_switch_cut_short_after_the_old_job_was_retired_is_finished_later(tmp_path, monkeypatch):
    """A Pause pressed after the switch had read the stage's state and retired the old motion job: t.use() found it and
    the rest was skipped for good - the picker stayed on the old job's micrographs. Now the rest is owed and made at
    the next tick."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c = p.job(S.apply(p, "motion", dict(dose_total=50), "again")["catchup"])
    L.tick(p)
    _caught_up(p, c)
    real, fired = L.replace._retire, []

    def retire(project, jid, *a, **kw):              # (the press lands between the retire and the stage's new job)
        out = real(project, jid, *a, **kw)
        if int(jid) == mc.id and not fired:
            fired.append(1)
            L.set_stage(project, "motion", state="paused")
        return out
    monkeypatch.setattr(L.replace, "_retire", retire)
    L.tick(p)
    monkeypatch.setattr(L.replace, "_retire", real)
    assert fired
    d = L.load(p)["stages"]
    assert int(d["motion"]["job"]) == c.id and d["motion"]["state"] == "paused"
    L.tick(p)
    d = L.load(p)["stages"]
    assert int(p.job(int(d["pick"]["job"])).params["micrographs"]) == c.id   # the picker follows the new job
    assert not d["motion"].get("switch_owed")


def test_a_motion_switch_keeps_the_pick_stages_new_settings(tmp_path):
    """The pick stage catching up with new settings when the motion stage switched: the picker made again on the new
    micrographs took the old picker's settings and the pick catch-up was retired - the user's change was lost."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    cp = S.apply(p, "pick", dict(diameter_a=180.0), "again")["catchup"]
    c = p.job(S.apply(p, "motion", dict(dose_total=50), "again")["catchup"])
    L.tick(p)
    _caught_up(p, c)
    L.tick(p)
    d = L.load(p)["stages"]
    n = p.job(int(d["pick"]["job"]))
    assert int(d["motion"]["job"]) == c.id and int(n.params["micrographs"]) == c.id
    assert float(n.params["diameter_a"]) == 180.0 and n.id not in (pk.id, cp)
    assert not d["pick"].get("catchup") and p.job(cp).status in ("cancelled", "finished") and \
        p.job(cp).params.get("live_replaced")
