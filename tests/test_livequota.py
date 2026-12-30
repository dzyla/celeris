# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live session's GPU quota (livequota.py): which jobs are the session's, the GPUs a session job may take, the trim of a
job taking every idle GPU, the cap on jobs elsewhere, the scheduler's claim and the session's GPU share under it. CPU only.

    pytest -q tests/test_livequota.py
"""
import pytest

from celeris import gpulock, livequota, livesession, scheduler
from celeris.project import Project


@pytest.fixture
def p(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_QUEUE_GPUS", "0,1,2,3")
    return Project(str(tmp_path / "P"))


def _job(p, type_="Refine3D", status="queued", **params):
    j = p.new_job(type_, params, [], "")
    p.set_status(j, status, {})
    return p.job(j.id)


def _session(p, kind="spa", **params):
    with livequota.making(kind):
        return _job(p, **params)


def _running(p, gpus, **params):
    j = _session(p, status="running", **params)
    p.set_params(j, run_gpus=list(gpus))
    return p.job(j.id)


def test_clean_takes_numbers_and_lists_and_refuses_the_rest():
    assert livequota.clean({}) == dict(gpus=[], max_gpus=0, cluster_jobs=0)
    assert livequota.clean(dict(gpus="2, 0,2", max_gpus="1", cluster_jobs=4)) == dict(gpus=[0, 2], max_gpus=1,
                                                                                     cluster_jobs=4)
    assert livequota.clean(dict(gpus=["1", 3]))["gpus"] == [1, 3]
    for bad in (dict(gpus=["a"]), dict(gpus=[-1]), dict(gpus=[True]), dict(max_gpus=-1), dict(max_gpus=1.5),
                dict(cluster_jobs="x"), dict(max_gpus=10_000), dict(memory=4)):
        with pytest.raises(ValueError):
            livequota.clean(bad)


def test_set_quota_keeps_it_and_tells_the_page(p):
    q = livequota.set_quota(p, gpus=[1, 2], max_gpus=1)
    assert q == dict(gpus=[1, 2], max_gpus=1, cluster_jobs=0)
    assert livequota.set_quota(p, cluster_jobs=3) == dict(gpus=[1, 2], max_gpus=1, cluster_jobs=3)   # (only what is given)
    st = livesession.status(p)
    assert st["quota"]["quota"] == dict(gpus=[1, 2], max_gpus=1, cluster_jobs=3) and st["quota"]["limited"]
    assert "GPU 1, 2" in st["quota"]["text"] and "at most 1 at once" in st["quota"]["text"]
    assert any("GPU quota" in e["text"] for e in livesession.load(p)["events"])
    with pytest.raises(ValueError):
        livequota.set_quota(p, gpus=["x"])
    assert livequota.get(p)["gpus"] == [1, 2]                     # (a refused change leaves it as it was)


def test_jobs_made_by_the_session_are_its_own_and_others_are_not(p):
    mine = _session(p)
    other = _job(p)
    assert mine.params.get("live_session") == "spa" and livequota.member(p, mine)
    assert not livequota.member(p, other)
    with livequota.making("sta"):
        assert _job(p).params.get("live_session") == "sta"
    # a job the user chose for a running stage is the session's too
    d = livesession.load(p)
    d["stages"]["refine"].update(job=other.id, state="running")
    livesession.save(p, d)
    assert livequota.member(p, p.job(other.id))
    d["stages"]["refine"]["state"] = "stopped"
    livesession.save(p, d)
    assert not livequota.member(p, p.job(other.id))
    # released from the session: no longer under its quota
    livesession.release(p, mine)
    assert not livequota.member(p, p.job(mine.id))


def test_no_quota_or_not_the_session_leaves_the_pool_alone(p):
    j = _session(p)
    assert livequota.narrow(p, j, [0, 1, 2, 3]) == ([0, 1, 2, 3], None)
    livequota.set_quota(p, gpus=[1])
    assert livequota.narrow(p, _job(p), [0, 1, 2, 3]) == ([0, 1, 2, 3], None)


def test_the_quota_gpus_narrow_the_pool_and_refuse_a_job_pinned_elsewhere(p):
    livequota.set_quota(p, gpus=[1, 2])
    assert livequota.narrow(p, _session(p), [0, 1, 2, 3]) == ([1, 2], None)
    pool, why = livequota.narrow(p, _session(p, gpus="0"), [0, 1, 2, 3])
    assert pool == [] and "asks for GPU 0" in why and "GPU 1,2" in why
    pool, why = livequota.narrow(p, _session(p), [0, 3])         # (a queue without the session's cards)
    assert pool == [] and "not in this queue" in why


def test_at_most_n_gpus_shares_the_cards_held_or_waits(p):
    livequota.set_quota(p, max_gpus=1)
    j = _session(p)
    assert livequota.narrow(p, j, [0, 1, 2, 3]) == ([0, 1, 2, 3], None)   # nothing held: any one card
    _running(p, [2])
    assert livequota.narrow(p, j, [0, 1, 2, 3]) == ([2], None)            # one held: that card only (shared)
    _job(p, status="running")                                              # (another user's job does not count)
    pool, why = livequota.narrow(p, j, [0, 1, 3])                          # the held card not in this pool
    assert pool == [] and "1 of 1 GPUs in use" in why
    pool, why = livequota.narrow(p, _session(p, gpus="3"), [0, 1, 2, 3])
    assert pool == [] and "asks for GPU 3" in why


def test_a_job_taking_every_idle_gpu_gets_no_more_than_the_quota_leaves(p):
    livequota.set_quota(p, max_gpus=2)
    _running(p, [0])
    trim = livequota.capper(p, _session(p, gpus="all"))
    assert trim([1, 2, 3]) == [1]                                # one held, room for one more
    assert trim([0, 1, 2]) == [0, 1]
    assert trim(None) is None
    two = livequota.capper(p, _session(p, gpus="any:2"))         # asks for two new cards, room for one: waits
    assert two([1, 2]) is None and two([0, 1]) == [0, 1]
    named = livequota.capper(p, _session(p, gpus="1,2"))         # named cards: all of them or none
    assert named([1, 2]) is None
    assert livequota.capper(p, _job(p, gpus="all"))([1, 2, 3]) == [1, 2, 3]   # (not the session's)


def test_claim_job_waits_with_the_reason_and_places_inside_the_quota(p, monkeypatch):
    monkeypatch.setattr(gpulock, "ledger", lambda: None)
    monkeypatch.setattr(scheduler, "free_gb_nvidia", lambda g: 40.0)
    livequota.set_quota(p, gpus=[1, 2], max_gpus=1)
    first = _session(p)
    got = scheduler.claim_job(p, first, [0, 1, 2, 3])
    assert got is not None and got.gpus[0] in (1, 2)
    _running(p, got.gpus)
    second = _session(p, jobs_per_gpu=2)
    got2 = scheduler.claim_job(p, second, [0, 1, 2, 3], per=2)
    assert got2 is not None and got2.gpus == got.gpus             # shares the session's card, never a free one
    third = _session(p)                                            # one job a GPU: no room on the held card
    assert scheduler.claim_job(p, third, [0, 1, 2, 3]) is None
    pinned = _session(p, gpus="0")
    assert scheduler.claim_job(p, pinned, [0, 1, 2, 3]) is None
    assert p.summary_of(pinned)["gpu_wait"].startswith("session GPU quota")
    free = _job(p)                                                 # not the session's: the free cards as ever
    got3 = scheduler.claim_job(p, free, [0, 1, 2, 3])
    assert got3 is not None


def test_jobs_elsewhere_are_capped(p, monkeypatch):
    from celeris import cluster
    livequota.set_quota(p, cluster_jobs=1)
    away = _running(p, [])
    p.set_params(away, run_device="cluster")
    nxt = _session(p)
    why = livequota.cluster_room(p, nxt)
    assert why == "session quota: 1 of 1 jobs on other machines"
    assert not cluster.quota_room(p, nxt) and p.summary_of(nxt)["gpu_wait"] == why
    assert livequota.cluster_room(p, _job(p)) is None              # (not the session's)
    p.set_status(p.job(away.id), "finished", {})
    assert cluster.quota_room(p, nxt) and "gpu_wait" not in p.summary_of(nxt)
    assert livequota.usage(p)["elsewhere"] == 0


def test_the_session_share_counts_the_quota_cards(p, monkeypatch):
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [0, 1, 2, 3])
    monkeypatch.setattr(livesession.gpus, "_fits", lambda gpus: 5)
    assert livesession.gpu_share(p)["class2d"] is None             # 4 cards: 2D and 3D a card each
    livequota.set_quota(p, gpus=[0, 1])
    assert livequota.gpu_count(p, [0, 1, 2, 3]) == 2
    assert livesession.gpu_share(p)["class2d"] == 3                # 2 cards: the two-card rule
    livequota.set_quota(p, gpus=[], max_gpus=1)
    assert livesession.gpu_share(p)["class2d"] == 5                # 1 card: all five share it
    from celeris import livesta
    assert livesta.share(p) == len(livesta.GPU_STAGES)


def test_a_held_card_with_a_free_slot_is_used_before_the_quota_refuses(p, monkeypatch):
    # quota 3 cards, two held (0, 1, one job each, two jobs a card): a job asking for two GPUs gets one new card and a
    # held one, where place() alone would choose two idle cards (2, 3) and the trim would refuse it
    livequota.set_quota(p, max_gpus=3)
    _running(p, [0, 1])
    j = _session(p, gpus="any:2")
    trim = livequota.capper(p, j)
    use = {0: 1, 1: 1, 2: 0, 3: 0}
    assert trim(scheduler.one_slice(scheduler.place(j, use, 2, eligible=[0, 1, 2, 3]))) is None
    got = scheduler.place_in_quota(j, use, 2, 0, None, [0, 1, 2, 3], trim)
    assert got is not None and len(got) == 2 and len(set(got) - {0, 1}) <= 1


def test_a_card_held_by_a_job_still_exiting_counts(p, monkeypatch):
    livequota.set_quota(p, max_gpus=1)
    j = _running(p, [2])
    p.set_params(j, run_pid=12345)
    p.set_status(p.job(j.id), "cancelled", {})                    # stopped, its process not gone yet
    monkeypatch.setattr(scheduler, "_job_process_alive", lambda project, params: True)
    assert livequota.held_gpus(p) == {2}
    monkeypatch.setattr(scheduler, "_job_process_alive", lambda project, params: False)
    assert livequota.held_gpus(p) == set()


def test_one_submission_is_one_job_elsewhere(p):
    livequota.set_quota(p, cluster_jobs=2)
    chain = [_running(p, []) for _ in range(3)]                     # a movie chain: three jobs, one cluster job
    for j in chain:
        p.set_params(j, run_device="cluster", cluster_lane="fake", cluster_id="1001")
    nxt = _session(p)
    assert livequota.cluster_room(p, nxt) is None                    # one submission of two
    other = _running(p, [])
    p.set_params(other, run_device="cluster", cluster_lane="fake", cluster_id="1002")
    assert livequota.cluster_room(p, nxt) == "session quota: 2 of 2 jobs on other machines"
    assert livequota.usage(p)["elsewhere"] == 2
