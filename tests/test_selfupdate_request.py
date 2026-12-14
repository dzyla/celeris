# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An update asked for by a script or an agent (`celeris web update`, cel.update_dashboard; selfupdate.request_update / cli_update,
POST /api/project/update/run {by: "cli"}): the owner's switch (requests_setting: CELERIS_UPDATE_REQUESTS over lanes.yaml local
update_requests, off by default), who asked kept as requested_by, the CLI's exit codes and words for every outcome, and a real
dashboard of a scratch checkout updated by the CLI (Linux: exec + /proc). CPU only; no network: the remote is a local folder.

    pytest -q tests/test_selfupdate_request.py
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from celeris import selfupdate as su
from test_selfupdate import Repo, Web, _fill, _finish, _free_port, _updates, _wait, client, flow, g, repo  # noqa: F401

H = {"X-Celeris-Update": "1"}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("CELERIS_UPDATE_REQUESTS", raising=False)


# ------------------------------------------------------------------------------------------------- the switch
def test_requests_off_by_default_env_over_lanes_yaml(repo, monkeypatch):
    assert su.requests_setting() == (False, "")
    su.save_requests_setting(True)
    assert su.requests_setting() == (True, "setting")
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", "off")
    assert su.requests_setting() == (False, "env")
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", "1")
    su.save_requests_setting(False)
    assert su.requests_setting() == (True, "env")
    assert su.auto_setting()[0] is False                     # (a switch of its own: automatic updates stay off)


def test_run_by_cli_is_refused_while_the_switch_is_off_and_names_it(client, monkeypatch):
    c, repo, done = client
    repo.push()
    r = c.post("/api/project/update/run", json={"confirm": True, "by": "cli"}, headers=H)
    det = r.json()["detail"]
    assert r.status_code == 409 and "owner's switch" in det and "Project > Compute & storage" in det and "update_requests" in det
    assert "CELERIS_UPDATE_REQUESTS" not in det and "true" not in det and "Turn on" not in det      # (no recipe for the caller)
    r = c.post("/api/project/update/run", json={"confirm": True}, headers=H)           # the page's dialog: not this switch
    assert r.status_code == 409 and "cannot restart itself" in r.json()["detail"]
    assert c.post("/api/project/update/run", json={"confirm": True, "by": "page"}, headers=H).status_code == 400
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", "on")
    r = c.post("/api/project/update/run", json={"confirm": True, "by": "cli"}, headers=H)
    assert r.status_code == 409 and "cannot restart itself" in r.json()["detail"]      # past the switch: the button's own refusals
    r = c.post("/api/project/update/run", json={"confirm": True, "by": "cli"}, headers={**H, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403                                                         # (the cross-site rule as before)
    assert c.post("/api/project/update/run", json={"confirm": True, "by": "cli"}).status_code == 400    # (and the header)
    assert not done


def test_the_switch_from_the_page_and_its_two_refusals(client, monkeypatch):
    c, repo, done = client
    d = c.get("/api/project/update").json()
    assert d["requests"] == dict(on=False, by="", settable=True)
    r = c.post("/api/project/update/setting", json={"requests": True}, headers=H)
    assert r.status_code == 200 and r.json()["requests"]["on"] and su.requests_setting() == (True, "setting")
    assert c.post("/api/project/update/setting", json={"requests": False}, headers=H).json()["requests"]["on"] is False
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", "on")
    r = c.post("/api/project/update/setting", json={"requests": False}, headers=H)
    assert r.status_code == 409 and "CELERIS_UPDATE_REQUESTS" in r.json()["detail"]
    r = c.post("/api/project/update/setting", json={"auto": True, "requests": False}, headers=H)
    assert r.status_code == 409 and su.auto_setting()[0] is False          # (refused: auto not saved either)
    monkeypatch.delenv("CELERIS_UPDATE_REQUESTS")
    monkeypatch.setattr(su.Updates, "network_open", lambda self: True)
    r = c.post("/api/project/update/setting", json={"requests": True}, headers=H)
    assert r.status_code == 409 and "without a password" in r.json()["detail"] and su.requests_setting()[0] is False
    assert c.post("/api/project/update/setting", json={"requests": False}, headers=H).status_code == 200    # (off: always)


def test_switch_values_must_be_booleans(client):
    """M7: "false" as a string is not on."""
    c, repo, done = client
    for k in ("requests", "auto", "check"):
        r = c.post("/api/project/update/setting", json={k: "false"}, headers=H)
        assert r.status_code == 400 and "true or false" in r.json()["detail"], k
    assert su.requests_setting()[0] is False and su.auto_setting()[0] is False


def test_changes_of_the_switch_are_in_the_audit_trail(flow, tmp_path):
    """M6: who turned it on or off, in the trail of the project the dashboard serves; the scope said."""
    from fastapi.testclient import TestClient

    from celeris import audit, webapp
    from celeris.project import Project
    repo, done, w = flow
    prj = Project(str(tmp_path / "proj"))
    c = TestClient(webapp.create(w, prj.root))
    webapp.stop_background()
    c.headers["X-Celeris-Project"] = prj.root
    assert c.post("/api/project/update/setting", json={"requests": True}, headers=H).status_code == 200
    assert c.post("/api/project/update/setting", json={"requests": True}, headers=H).status_code == 200     # (no change: no entry)
    assert c.post("/api/project/update/setting", json={"requests": False, "auto": False}, headers=H).status_code == 200
    got = [(e["details"]["setting"], e["details"]["on"]) for e in audit.entries(prj, action="dashboard.update_setting")]
    assert got == [("update_requests", True), ("update_requests", False)]
    e = audit.entries(prj, action="dashboard.update_setting")[0]
    assert "every dashboard" in e["details"]["scope"] and e["actor"].get("user")


def test_check_says_when_its_answer_is_the_last_checks(client):
    c, repo, done = client
    assert c.post("/api/project/update/check", json={}, headers=H).json()["check_cached"] is False
    assert c.post("/api/project/update/check", json={}, headers=H).json()["check_cached"] is True      # (within MIN_CHECK_S)


# ------------------------------------------------------------------------------------------------- who asked
def test_an_update_asked_for_keeps_who_asked_in_the_restart_state_and_the_history(flow):
    repo, done, w = flow
    new = repo.push()
    lines = []
    u = _updates(w, log=lines.append)
    by = dict(name="ana", os_user="ana", frontend="dashboard", via="cli", reason="scheduled maintenance",
              agent=dict(name="Claude Code", model="m1", declared=True))
    ok, why = u.begin(by=by)
    assert ok, why
    _finish(u)
    assert repo.head() == new and len(done) == 1
    s = done[0]
    assert s["to_commit"] == new and s["requested_by"] == by and "kind" not in s          # (an update, not a restart)
    assert su.requester_text(by) == "ana (agent Claude Code, model m1): scheduled maintenance"
    assert any("asked for by ana (agent Claude Code, model m1): scheduled maintenance" in x for x in lines), lines
    assert su._rescue.read_history(repo.clone)["entries"][-1]["asked_by"].startswith("ana")
    done.clear()
    u2 = _updates(w)                                          # the button's own update: no requested_by
    repo.push("celeris/other.py", "y = 1\n", "more")
    assert u2.begin()[0]
    _finish(u2)
    assert done and "requested_by" not in done[0]


def test_route_records_the_login_the_reason_and_the_declared_agent(client, monkeypatch):
    c, repo, done = client
    got = []
    monkeypatch.setattr(su.Updates, "begin", lambda self, auto=False, by=None: (got.append(by), (True, ""))[1])
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", "1")
    body = dict(confirm=True, by="cli", reason="agent: tube <round> I", agent=dict(name="Claude Code", model="claude-x", evil="no"))
    assert c.post("/api/project/update/run", json=body, headers=H).status_code == 200
    by = got[0]
    assert by["via"] == "cli" and by["reason"] == "agent: tube round I" and by["name"]            # (cut to plain text)
    assert by["agent"] == dict(name="Claude Code", model="claude-x", declared=True)
    assert c.post("/api/project/update/run", json=dict(confirm=True), headers=H).status_code == 200 and got[1] is None


def test_with_a_guard_started_is_the_guards_word(flow, monkeypatch, tmp_path):
    """A restart a guard watches: the new process writes the guard's marker but leaves "started" (and the commit's good mark)
    to the guard's own check; without a guard it notes them itself."""
    import threading
    import time
    repo, done, w = flow
    monkeypatch.setattr(su._rescue, "answers", lambda host, port: (True, ""))
    head = repo.head()
    for guarded in (True, False):
        eid = su._rescue.record(repo.clone, by="dashboard", **{"from": head, "to": head}, result="restarting")
        u = _updates(w)
        u.port = 1
        marker = str(tmp_path / f"marker{guarded}")
        u.after = dict(entry=eid, **({"guard_marker": marker} if guarded else {}))
        seen = []
        if guarded:                         # the guard: once the marker is there, its check, verdict and cleanup

            def guard():
                t0 = time.monotonic()
                while not os.path.exists(marker) and time.monotonic() - t0 < 10:
                    time.sleep(0.02)
                time.sleep(0.2)
                seen.append(next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)["result"])
                su._rescue.amend(repo.clone, eid, result="started", words="the guard's check")
                os.unlink(marker)
            th = threading.Thread(target=guard)
            th.start()
        u._serving(limit=5, guard_wait=5)
        e = next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)
        assert e["result"] == "started"
        if guarded:
            th.join()
            assert seen == ["restarting"] and e["words"] == "the guard's check"     # (not this process's word)
        assert u.restart_entry(su.install())["result"] == e["result"]


def test_a_guard_that_died_without_a_verdict(flow, monkeypatch, tmp_path):
    """The guard of a restart that serves ends without a verdict (its session killed): the marker it would remove stays and
    the entry stays "restarting"; past the guard's time the restarted process notes "started" and the commit good itself
    (`_rescue.py back` / last_good skipped it). A marker already removed is a guard ending with its verdict: left to it."""
    import threading
    import time
    repo, done, w = flow
    monkeypatch.setattr(su._rescue, "answers", lambda host, port: (True, ""))
    head = repo.head()
    eid = su._rescue.record(repo.clone, by="dashboard", **{"from": head, "to": head}, result="restarting")
    u = _updates(w)
    u.port = 1
    u.after = dict(entry=eid, guard_marker=str(tmp_path / "marker"))
    assert u.running["commit"] == head and not any(g_["commit"] == head for g_ in su._rescue.read_history(repo.clone)["good"])
    monkeypatch.setenv("CELERIS_UPDATE_GUARD_S", "0.3")      # (the guard's time, then GUARD_GONE_S more)
    monkeypatch.setattr(su, "GUARD_GONE_S", 0.0, raising=False)
    u._serving(limit=5)
    e = next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)
    assert e["result"] == "started" and "no verdict" in e["words"]
    assert any(g_["commit"] == head for g_ in su._rescue.read_history(repo.clone)["good"])
    # the marker gone (the guard's cleanup under way), the entry not yet amended: not this process's to note
    eid = su._rescue.record(repo.clone, by="dashboard", **{"from": head, "to": head}, result="restarting")
    marker = str(tmp_path / "marker2")
    u.after = dict(entry=eid, guard_marker=marker)

    def cleanup():
        t0 = time.monotonic()
        while not os.path.exists(marker) and time.monotonic() - t0 < 10:
            time.sleep(0.02)
        os.unlink(marker)
    th = threading.Thread(target=cleanup)
    th.start()
    u._serving(limit=5, guard_wait=0.5)
    th.join()
    assert next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)["result"] == "restarting"


def test_no_verdict_timer_is_the_guards_and_a_verdict_is_never_overwritten(flow, monkeypatch, tmp_path):
    """The wait before "the guard gave no verdict" is the restart state's guard_until (the old process's guard
    timeout), not this code's GUARD_S; and the entry becomes "started" only while it is still "restarting": a verdict the
    guard writes between the last look and the amend (here: as the marker is looked at) stays, and the commit is not marked
    good."""
    import threading
    import time
    repo, done, w = flow
    monkeypatch.setattr(su._rescue, "answers", lambda host, port: (True, ""))
    monkeypatch.setenv("CELERIS_UPDATE_GUARD_S", "3600")                 # (this code's own timeout: not the one to wait for)
    head = repo.head()
    eid = su._rescue.record(repo.clone, by="dashboard", **{"from": head, "to": head}, result="restarting")
    u = _updates(w)
    u.port = 1
    u.after = dict(entry=eid, guard_marker=str(tmp_path / "marker"), guard_until=time.time() + 0.3)
    th = threading.Thread(target=u._serving, kwargs=dict(limit=5), daemon=True)
    th.start()
    th.join(10)
    assert not th.is_alive()
    e = next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)
    assert e["result"] == "started" and "no verdict" in e["words"]
    # the guard's verdict lands just before the amend
    good0 = [g_ for g_ in su._rescue.read_history(repo.clone)["good"]]
    eid = su._rescue.record(repo.clone, by="dashboard", **{"from": head, "to": head}, result="restarting")
    marker = str(tmp_path / "marker2")
    u.after = dict(entry=eid, guard_marker=marker)
    real = os.path.exists

    def exists(p):
        if p == marker and real(p):
            su._rescue.amend(repo.clone, eid, result="put_back", words="the guard put it back")
        return real(p)
    monkeypatch.setattr(su.os.path, "exists", exists)
    hist = su._rescue.read_history(repo.clone)
    hist["good"] = [g_ for g_ in hist["good"] if g_["commit"] != head]
    su._rescue._save(su._rescue.history_file(repo.clone), hist)
    u._serving(limit=5, guard_wait=0.1)
    monkeypatch.setattr(su.os.path, "exists", real)
    e = next(x for x in su._rescue.read_history(repo.clone)["entries"] if x["id"] == eid)
    assert e["result"] == "put_back" and e["words"] == "the guard put it back"
    assert not any(g_["commit"] == head for g_ in su._rescue.read_history(repo.clone)["good"]) and good0


def test_no_port_means_no_entry_to_wait_for(flow):
    """Without a port there is neither a guard nor _serving to write "started": the payload has no entry to wait for."""
    repo, done, w = flow
    eid = su._rescue.record(repo.clone, by="dashboard", **{"from": repo.head(), "to": repo.head()}, result="restarting")
    u = _updates(w)
    u.after = dict(entry=eid)
    assert u.port is None and u.payload()["restart_entry"] is None
    u.port = 8799
    assert u.payload()["restart_entry"]["result"] == "restarting"


# ------------------------------------------------------------------------------------------------- the CLI's words and exit codes
A, B = "a" * 40, "b" * 40
E = "1700000000000-42"


def _fake(monkeypatch, check, run=None, boots=(), updates=(), detail=None):
    """One dashboard of this account. /check answers `check`; /run `run` (default: accepted, by the process of boot 1.0 on A;
    a list: in turn, as `check`);
    /boot answers boot0 (1.0, A) and then `boots` in turn, GET /update `updates` in turn, GET /update?detail=1 `detail` (the
    last of each list repeated)."""
    from celeris import dashboards
    rec = dict(pid=4242, port=8799, base="http://127.0.0.1:8799", key="k")
    monkeypatch.setattr(dashboards, "running", lambda: [rec])
    monkeypatch.setattr(dashboards, "verify", lambda r: "answers")
    calls = []
    boots = [dict(boot=1.0, commit=A, label="aaaaaaa")] + list(boots)
    updates = list(updates) or [{}]
    runs = list(run) if isinstance(run, list) else [run or (200, dict(boot=1.0, version=dict(commit=A)))]
    checks = list(check) if isinstance(check, list) else [check]

    def take(xs):
        return xs.pop(0) if len(xs) > 1 else xs[0]

    def call(base, path, headers, body=None, timeout=20.0):
        calls.append((path, body))
        if path.endswith("/boot"):
            b = take(boots)
            return (b["http"], {}) if "http" in b else (200, b)
        if path.endswith("/check"):
            c = take(checks)
            return c if isinstance(c, tuple) else (200, c)
        if path.endswith("/run"):
            return take(runs)
        if path.endswith("detail=1"):
            return 200, detail if detail is not None else checks[0]
        return 200, take(updates)
    monkeypatch.setattr(su, "_dashboard_call", call)
    monkeypatch.setattr(su.time, "sleep", lambda s: None)
    return calls


def _check(state, head=A, **r):
    return dict(version=dict(commit=A, label="aaaaaaa"), head=head, install=dict(branch="main"), requests=dict(on=True), no_button="",
                result=dict(state=state, checked_at=su.time.time(), **r), check_cached=False)


def _entry(result, words=""):
    return dict(restart_entry=dict(id=E, result=result, words=words, to=B))


def _ran(calls):
    return any(p.endswith("/run") for p, _ in calls)


def test_cli_already_current_exits_0_and_asks_for_nothing(monkeypatch, capsys):
    calls = _fake(monkeypatch, _check("up_to_date"))
    assert su.cli_update([]) == 0
    assert "Already at aaaaaaa" in capsys.readouterr().out and not _ran(calls)


def test_cli_updates_and_waits_for_the_guards_verdict(monkeypatch, capsys):
    calls = _fake(monkeypatch, _check("behind", behind=2, remote_commit=B),
                  boots=[dict(boot=1.0, commit=A), dict(boot=2.0, pid=4242, commit=B, label="bbbbbbb")],
                  updates=[dict(progress=dict(phase="pulling", log=["git pull --ff-only origin main", "Fast-forward"])),
                           _entry("restarting"), _entry("restarting"), _entry("started")])
    monkeypatch.setenv("AI_AGENT", "claude-code")
    assert su.cli_update(["--reason", "scheduled maintenance"]) == 0
    out = capsys.readouterr().out
    assert "2 new commits, newest bbbbbbb (asked now)" in out and "  git pull --ff-only origin main\n  Fast-forward" in out
    assert "waiting for the guard's check" in out and "Updated: the dashboard restarted" in out and "runs bbbbbbb" in out
    assert sum(p == "/api/project/update" for p, _ in calls) == 4           # (not done at the first answer of the new process)
    body = next(b for p, b in calls if p.endswith("/run"))
    assert body["by"] == "cli" and body["confirm"] is True and body["reason"] == "scheduled maintenance"
    assert body["agent"].get("name") == "Claude Code"                  # (what this process's environment says it is)
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), boots=[dict(boot=2.0, pid=4242, commit=B, label="bbbbbbb")],
          updates=[_entry("started")])
    lines = []
    r = su.request_update(reason="x", say=lines.append)
    assert r["status"] == "updated" and r["before"] == A and r["after"] == B and r["code"] == 0 and lines[-1] == r["message"]


def test_cli_a_restart_between_its_two_questions_is_not_an_update_that_stopped(monkeypatch, capsys):
    """The old process answers /boot, the new one the progress asked right after it (idle: nothing goes on there): the restart
    is followed to the guard's verdict, the request not made again."""
    calls = _fake(monkeypatch, _check("behind", remote_commit=B, behind=1),
                  boots=[dict(boot=1.0, commit=A, label="a"), dict(boot=1.0, commit=A, label="a"), dict(boot=2.0, commit=B, label="b", pid=8)],
                  updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="pulling", log=["pull"])),
                           dict(boot=2.0, version=dict(commit=B), progress=dict(phase="idle", log=[])),
                           dict(boot=2.0, version=dict(commit=B), progress=dict(phase="idle", log=[]), **_entry("started"))])
    assert su.cli_update([]) == 0
    out = capsys.readouterr().out
    assert "Updated: the dashboard restarted" in out and "waiting for the guard's check" in out, out
    assert "stopped without a restart" not in out and "Asking again" not in out, out
    assert sum(p.endswith("/run") for p, _ in calls) == 1


def test_cli_a_rollback_after_the_new_commit_first_answers_is_put_back(monkeypatch, capsys):
    """The new process answers on the new commit, then the guard stops it and starts the old command again."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          boots=[dict(boot=2.0, commit=B, label="bbbbbbb"), dict(boot=2.0, commit=B, label="bbbbbbb"), dict(http=0),
                 dict(boot=3.0, commit=A, label="aaaaaaa")],
          updates=[_entry("restarting"), _entry("restarting"),
                   _entry("put_back", "The dashboard did not start on bbbbbbb: HTTP 500 on /project.")])
    assert su.cli_update([]) == 1
    out = capsys.readouterr().out
    assert "waiting for the guard's check" in out and "the update was put back" in out and "HTTP 500 on /project" in out
    assert "Updated" not in out
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), boots=[dict(boot=2.0, commit=B, label="bbbbbbb")],
          updates=[_entry("restarting"), _entry("did_not_start", "no answer on port 8799 after 120 s")])
    r = su.request_update()
    assert r["status"] == "put_back" and r["code"] == 1 and "did_not_start" in r["message"]


def test_cli_a_local_head_is_never_reported_as_updated(monkeypatch, capsys):
    """HEAD moved to a commit that is not origin's (local commit, detached, diverged): refused, no /run."""
    for state in ("ahead", "detached", "diverged", "differs"):
        calls = _fake(monkeypatch, _check(state, head=B))
        assert su.cli_update(["--timeout", "1"]) == 1, state
        out = capsys.readouterr().out
        assert "Not updated" in out and "celeris web restart" in out and not _ran(calls), state


def test_cli_a_commit_pulled_by_hand_at_origins_commit_is_restarted_onto(monkeypatch, capsys):
    calls = _fake(monkeypatch, _check("up_to_date", head=B), boots=[dict(boot=2.0, commit=B, label="bbbbbbb")], updates=[_entry("started")])
    assert su.cli_update([]) == 0 and "Updated" in capsys.readouterr().out and _ran(calls)


def test_cli_waits_from_the_process_that_took_the_request(monkeypatch, capsys):
    """M1: a restart by someone else during the check (boot 1.0 -> 5.0 on the same commit) is not taken for a put-back."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=(200, dict(boot=5.0, version=dict(commit=A))),
          boots=[dict(boot=5.0, commit=A), dict(boot=6.0, commit=B, label="bbbbbbb")], updates=[{}, _entry("started")])
    assert su.cli_update([]) == 0 and "Updated" in capsys.readouterr().out


def test_cli_follows_an_update_already_going_on(monkeypatch, capsys):
    """M2: the page's or an automatic update is going on: followed, its outcome reported."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=(409, dict(detail="An update is already going on.")),
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=B, label="bbbbbbb")],
          updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="pulling", log=[])), {}, _entry("started")])
    assert su.cli_update([]) == 0
    out = capsys.readouterr().out
    assert "following it" in out and "Updated" in out


C = "c" * 40
BLOCKED = (409, dict(detail="a 2D run inside the dashboard"))


def test_cli_a_restart_going_on_is_waited_for_then_the_update_asked_again(monkeypatch, capsys):
    """Someone's Restart (progress restart) on the commit it runs is neither "put back" nor "Updated": once it is done,
    the update is asked for again on the new process."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          run=[(409, dict(detail="An update is already going on.")), (200, dict(boot=2.0, version=dict(commit=A)))],
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=A, label="aaaaaaa"),        # (the restart lands, on A)
                 dict(boot=2.0, commit=A), dict(boot=2.0, commit=A), dict(boot=3.0, commit=B, label="bbbbbbb")],
          updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="restarting", restart=True, log=[])),
                   dict(restart_entry=dict(id="r", result="started")), {}, _entry("started")])
    assert su.cli_update([]) == 0
    out = capsys.readouterr().out
    assert "restart of the dashboard is going on" in out and "a restart, not this update" in out and "Asking again" in out
    assert "put back" not in out and "Updated: the dashboard restarted" in out and "runs bbbbbbb" in out


def test_cli_a_restart_onto_an_older_commit_is_not_updated(monkeypatch, capsys):
    """The restart lands on C (a HEAD moved by hand, still behind origin's B): not "Updated" - origin's newest is not running."""
    _fake(monkeypatch, [_check("behind", behind=2, remote_commit=B), dict(_check("behind", behind=1, remote_commit=B), version=dict(commit=C))],
          run=[(200, dict(boot=1.0, version=dict(commit=A))), BLOCKED],
          boots=[dict(boot=2.0, commit=C, label="ccccccc")], updates=[_entry("started")])
    assert su.cli_update([]) == 1
    out = capsys.readouterr().out
    assert "not origin's newest commit (bbbbbbb)" in out and "Updated" not in out and "a 2D run inside" in out
    _fake(monkeypatch, [_check("behind", behind=2, remote_commit=B), dict(_check("up_to_date", head=C), version=dict(commit=C))],
          boots=[dict(boot=2.0, commit=C, label="ccccccc")], updates=[_entry("started")])
    assert su.cli_update([]) == 0 and "Updated" in capsys.readouterr().out             # (origin moved back: C is its newest now)


def test_cli_an_automatic_update_that_goes_back_to_waiting_is_not_waited_out(monkeypatch, capsys):
    """The followed automatic update finds a job running and goes back to idle: asked again at once, not 'still idle'."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=[(409, dict(detail="An update is already going on.")), BLOCKED],
          updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="waiting", log=[])), dict(progress=dict(phase="idle", log=[]))])
    assert su.cli_update(["--timeout", "2"]) == 1
    out = capsys.readouterr().out
    assert "stopped without a restart" in out and "a 2D run inside" in out and "Still idle" not in out


def test_cli_a_followed_update_that_fails_is_asked_again_once(monkeypatch, capsys):
    """The followed update (the page's or an automatic one) fails: its error need not be one the CLI's own request meets
    (a block cleared since), so the request is made once more; a second followed failure ends as failed (exit 1, its error)."""
    going = (409, dict(detail="An update is already going on."))
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=[going, (200, dict(boot=1.0, version=dict(commit=A)))],
          boots=[dict(boot=1.0, commit=A), dict(boot=1.0, commit=A), dict(boot=2.0, commit=B, label="bbbbbbb")],
          updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="waiting", log=[])),
                   dict(progress=dict(phase="failed", error="a 2D run inside the dashboard", log=[])), _entry("started")])
    assert su.cli_update([]) == 0
    out = capsys.readouterr().out
    assert "The update that was going on failed: a 2D run inside" in out and "Asking again" in out and "Updated" in out
    failing = [dict(boot=1.0, version=dict(commit=A), progress=dict(phase="waiting", log=[])),
               dict(progress=dict(phase="failed", error="no space left", log=[]))]
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=[going], updates=failing + failing)
    r = su.request_update(timeout=5)
    assert r["status"] == "failed" and r["code"] == 1 and "no space left" in r["message"]


def test_cli_a_followed_update_that_failed_after_its_pull_is_not_asked_again(monkeypatch, capsys):
    """The followed update pulled B and failed after that (the new code did not load and was put back, or pip
    failed): B itself is the cause, so it is not tried a second time (drain, pull, pip, verify and rollback once more) - exit
    1 with its error. Seen by git's "Updating a..b" in its log, or by the payload's broken commit being the target."""
    going = (409, dict(detail="An update is already going on."))
    log = ["git pull --ff-only origin main", "Updating aaaaaaa..bbbbbbb\nFast-forward", "Loading the new code"]
    for upd in ([dict(boot=1.0, version=dict(commit=A), progress=dict(phase="verifying", log=log)),
                 dict(progress=dict(phase="failed", error="bbbbbbb does not load: put back to aaaaaaa", log=log))],
                [dict(boot=1.0, version=dict(commit=A), progress=dict(phase="waiting", log=[])),
                 dict(auto=dict(broken=dict(commit=B)), progress=dict(phase="failed", error="pip failed", log=[]))]):
        calls = _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=[going, (200, dict(boot=1.0))], updates=upd)
        r = su.request_update(timeout=5)
        assert r["status"] == "failed" and r["code"] == 1 and "Asking again" not in capsys.readouterr().out
        assert sum(p_.endswith("/run") for p_, _ in calls) == 1


def test_cli_origin_moved_during_the_update_and_offline_after_it(monkeypatch, capsys):
    """The check saw B, origin moved and the pull took C (git's "Updating aaaaaaa..ccccccc"); origin cannot be reached for the
    check after the restart: updated (the commit the pull took from origin), not "offline" on a second attempt. Without that pull
    (a HEAD moved by hand to C) the offline check verifies nothing: asked again, exit 2."""
    offline = dict(_check("offline", error="no network"), version=dict(commit=C))
    log = ["git pull --ff-only origin main", "Updating aaaaaaa..ccccccc\nFast-forward\n celeris/x.py | 2 +-"]
    _fake(monkeypatch, [_check("behind", behind=1, remote_commit=B), offline],
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=C, label="ccccccc")],
          updates=[dict(progress=dict(phase="pulling", log=log)), _entry("started")])
    r = su.request_update(timeout=5)
    assert r["status"] == "updated" and r["code"] == 0 and r["after"] == C and "its pull took from origin" in r["message"]
    _fake(monkeypatch, [_check("behind", behind=1, remote_commit=B), offline],
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=C, label="ccccccc")],
          updates=[dict(progress=dict(phase="restarting", log=["update to ccccccc asked for by x: restarting"])), _entry("started")])
    r = su.request_update(timeout=5)
    assert r["code"] == 2 and r["status"] == "offline"


def _clock(monkeypatch):
    """A clock that each sleep of the wait loop moves on by its argument (0.5 s a poll)."""
    now = [1000.0]
    monkeypatch.setattr(su.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(su.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))


def test_cli_a_dashboard_that_served_then_stopped_is_not_said_to_answer(monkeypatch, capsys):
    """The new process answered, then ended (the guard's "served, then stopped"): /boot fails until the timeout; the words
    say it stopped answering, not that it answers (exit 3 either way). One slow or failed poll at the end is not
    "stopped answering" (/boot must fail for STOPPED_S, or a third of --timeout), and the words leave room for the guard
    putting the update back."""
    upd = [dict(progress=dict(phase="pulling", log=[])), _entry("restarting")]
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=B, label="bbbbbbb"), dict(http=0)], updates=upd)
    _clock(monkeypatch)
    r = su.request_update(timeout=30)
    assert r["code"] == 3 and "then stopped answering" in r["message"] and "answers on" not in r["message"]
    assert "puts it back if not" in r["message"] and "is noted started" not in r["message"]
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          boots=[dict(boot=1.0, commit=A)] + [dict(boot=2.0, commit=B, label="bbbbbbb")] * 55 + [dict(http=0)], updates=upd)
    _clock(monkeypatch)
    r = su.request_update(timeout=30)                 # (the last 2 s unanswered: a slow poll, not a stop)
    assert r["code"] == 3 and "The dashboard answers on bbbbbbb, but the guard had not accepted" in r["message"]
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          boots=[dict(boot=1.0, commit=A), dict(boot=2.0, commit=B, label="bbbbbbb")], updates=upd)
    _clock(monkeypatch)
    r = su.request_update(timeout=30)
    assert r["code"] == 3 and "The dashboard answers on bbbbbbb, but the guard had not accepted" in r["message"]


def test_cli_something_going_on_twice_is_busy(monkeypatch, capsys):
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B), run=[(409, dict(detail="An update is already going on."))],
          updates=[dict(boot=1.0, version=dict(commit=A), progress=dict(phase="idle", log=[]))])
    r = su.request_update(timeout=2)
    assert r["status"] == "busy" and r["code"] == 3 and "Run celeris web update again" in r["message"]


def test_cli_timeout_before_the_restart_is_not_a_failure_of_the_guard(monkeypatch, capsys):
    """M3: the queue's pass outlasts --timeout: exit 3, the phase named, nothing about the guard."""
    _fake(monkeypatch, _check("behind", behind=1, remote_commit=B),
          updates=[dict(progress=dict(phase="waiting", log=["Waiting for the queue to finish its pass"]))])
    r = su.request_update(timeout=0.05)
    assert r["status"] == "timeout" and r["code"] == 3 and "Still waiting" in r["message"] and "guard" not in r["message"]


def test_cli_check_only_says_what_would_refuse_it(monkeypatch, capsys):
    """M4 + M5: --check-only folds in the dashboard's refusals and blocks; it would update = 3, would be refused = 1."""
    c = _check("behind", behind=1, remote_commit=B)
    calls = _fake(monkeypatch, c, detail=dict(c, refusals=["Local changes in the checkout: pyproject.toml"], blocks=[]))
    assert su.cli_update(["--check-only"]) == 1
    assert "would be refused: Local changes" in capsys.readouterr().out and not _ran(calls)
    _fake(monkeypatch, c, detail=dict(c, no_button="This dashboard was not started by celeris-web, so it cannot restart itself."))
    assert su.cli_update(["--check-only"]) == 1 and "not started by celeris-web" in capsys.readouterr().out
    _fake(monkeypatch, c, detail=dict(c, requests=dict(on=False)))
    assert su.cli_update(["--check-only"]) == 1 and "owner's switch" in capsys.readouterr().out
    _fake(monkeypatch, c, detail=dict(c, refusals=[], blocks=[]))
    assert su.cli_update(["--check-only"]) == 3 and "would update it" in capsys.readouterr().out


@pytest.mark.parametrize("how, words", [
    ("switch", "owner's switch"),
    ("blocks", "a 2D run inside the dashboard"),
    ("dirty", "Local changes in the checkout"),
    ("put_back", "the update was put back"),
    ("diverged", "diverged"),
])
def test_cli_refusals_exit_1_with_the_reason(monkeypatch, capsys, how, words):
    run = {"switch": (409, dict(detail=su.REQUESTS_OFF)), "blocks": (409, dict(detail="a 2D run inside the dashboard"))}.get(how)
    updates = [dict(progress=dict(phase="failed", error="Local changes in the checkout: pyproject.toml"))] if how == "dirty" else []
    boots = [dict(boot=2.0, commit=A, label="aaaaaaa")] if how == "put_back" else []
    calls = _fake(monkeypatch, _check("diverged" if how == "diverged" else "behind", behind=1, remote_commit=B),
                  run=run, boots=boots, updates=updates)
    assert su.cli_update([]) == 1
    assert words in capsys.readouterr().out
    assert _ran(calls) == (how != "diverged")


def test_cli_cached_answer_offline_no_wait_and_statuses(monkeypatch, capsys):
    c = _check("behind", behind=1, remote_commit=B)
    c["check_cached"], c["result"]["checked_at"] = True, su.time.time() - 4
    _fake(monkeypatch, c)
    assert su.cli_update(["--no-wait"]) == 3                       # M5: started, not verified
    out = capsys.readouterr().out
    assert "the answer of the check" in out and "Update started" in out
    _fake(monkeypatch, _check("offline", error="could not resolve host"))
    assert su.cli_update([]) == 2 and "cannot be reached" in capsys.readouterr().out
    _fake(monkeypatch, (500, dict(detail="boom")))                  # M9: origin not asked = 2
    r = su.request_update()
    assert r["code"] == 2 and r["status"] == "not_asked"
    _fake(monkeypatch, _check("release_available"))                 # M9: no raw state words
    r = su.request_update()
    assert r["code"] == 1 and "by hand" in r["message"] and "release_available" not in r["message"]
    _fake(monkeypatch, c, boots=[])
    monkeypatch.setattr(su, "_dashboard_call", lambda *a, **kw: (401, dict(detail="password")))
    r = su.request_update()
    assert r["status"] == "refused" and r["code"] == 1               # M9: not "no_dashboard"
    from celeris import dashboards
    monkeypatch.setattr(dashboards, "running", lambda: [])
    assert su.request_update()["status"] == "no_dashboard"


def test_progress_lines_past_the_servers_200_line_window():
    assert su._new_lines(["a", "b", "c"], "") == ["a", "b", "c"]
    assert su._new_lines(["a", "b", "c"], "b") == ["c"]
    assert su._new_lines([f"l{k}" for k in range(3, 203)], "l200") == ["l201", "l202"]    # (an index would have stopped at 200)
    assert su._new_lines(["x", "y"], "gone") == ["y"]


def test_password_file_is_used_for_the_call_only(monkeypatch, tmp_path):
    """M8: cel.update_dashboard(password_file=) leaves the caller's environment as it was."""
    from celeris import dashboards
    monkeypatch.setattr(dashboards, "running", lambda: [])
    monkeypatch.delenv("CELERIS_WEB_PASSWORD_FILE", raising=False)
    assert su.request_update(password_file=str(tmp_path / "pw"))["status"] == "no_dashboard"
    assert "CELERIS_WEB_PASSWORD_FILE" not in os.environ
    monkeypatch.setenv("CELERIS_WEB_PASSWORD_FILE", "/mine")
    su.request_update(password_file=str(tmp_path / "pw"))
    assert os.environ["CELERIS_WEB_PASSWORD_FILE"] == "/mine"


def test_cli_entry_point_and_the_api():
    import celeris
    from celeris import api
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-m", "celeris.webapp", "update", "--help"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=repo_dir), timeout=60)
    assert r.returncode == 0 and "celeris web update" in r.stdout and "--reason" in r.stdout and "--check-only" in r.stdout
    assert "update_dashboard" in api.__all__ and celeris.update_dashboard is api.update_dashboard


# ------------------------------------------------------------------------------------------------- a real dashboard
@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="exec + /proc: Linux")
def test_real_dashboard_updated_by_the_cli(tmp_path, monkeypatch, capsys):
    """A scratch checkout served by a real dashboard: celeris web update is refused while the switch is off (naming it) and while
    the checkout has local changes; with both fixed it updates the dashboard in place onto origin's new commit (same pid, the
    new route answers), keeps who asked, and a second run says it is already there without restarting."""
    repo = Repo(tmp_path, fill=_fill)
    port = _free_port()
    conf = tmp_path / "config"
    lanes = str(tmp_path / "lanes.yaml")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELERIS", "GIT_"))}
    env.update(CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=repo.clone, CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off",
               CELERIS_LANES=lanes, CELERIS_CONFIG_DIR=str(conf), CELERIS_PROJECTS=str(conf / "projects.json"),
               CELERIS_CACHE_DIR=str(tmp_path / "cache"), CELERIS_WEB_NO_PASSWORD="1", CELERIS_UPDATE_MIN_CHECK_S="0")
    log = open(tmp_path / "dash.log", "ab")
    dash = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w")], env=env,
                            cwd=str(tmp_path), stdout=log, stderr=log)
    try:
        web = Web(port)
        d0 = web.wait_up()
        assert d0["requests"]["on"] is False and not d0["no_button"]
        monkeypatch.setenv("CELERIS_CONFIG_DIR", str(conf))          # (this account's dashboards: the scratch config's)
        monkeypatch.setenv("CELERIS_WEB_NO_PASSWORD", "1")
        monkeypatch.setenv("CELERIS_LANES", lanes)
        from test_selfupdate import _push_new_route
        new = _push_new_route(repo)
        old = repo.head()
        assert su.cli_update(["--reason", "agent: test"]) == 1
        out = capsys.readouterr().out
        assert "update_requests" in out and repo.head() == old
        assert web.post("/api/project/update/setting", dict(requests=True))["requests"]["on"] is True     # the page's switch
        with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
            f.write("# edited\n")
        assert su.cli_update(["--reason", "agent: test"]) == 1
        out = capsys.readouterr().out
        assert "Local changes" in out and repo.head() == old, out
        g(repo.clone, "checkout", "--", "pyproject.toml")
        boot0 = web.get("/api/project/update/boot")
        assert su.cli_update(["--reason", "agent: test", "--timeout", "240"]) == 0, open(tmp_path / "dash.log", encoding="utf-8").read()[-3000:]
        out = capsys.readouterr().out
        assert "Updated: the dashboard restarted" in out and new[:7] in out and "waiting for the guard's check" in out
        assert su._rescue.read_history(repo.clone)["entries"][-1]["result"] == "started"          # (the guard's verdict, before exit 0)
        b = web.get("/api/project/update/boot")
        assert b["boot"] != boot0["boot"] and b["pid"] == boot0["pid"] == dash.pid and b["commit"] == new and dash.poll() is None
        assert web.get("/api/project/update/added-by-the-update") == dict(yes=True)
        d = web.get("/api/project/update")
        rq = d["restarted"]["requested_by"]
        assert d["restarted"]["to_commit"] == new and rq["via"] == "cli" and rq["reason"] == "agent: test" and rq["name"]
        assert _wait(lambda: "on request: " in open(tmp_path / "dash.log", encoding="utf-8").read(), 30)
        assert su.cli_update([]) == 0 and f"Already at {new[:7]}" in capsys.readouterr().out
        assert web.get("/api/project/update/boot")["boot"] == b["boot"]                    # (no second restart)
    finally:
        dash.terminate()
        try:
            dash.wait(20)
        except subprocess.TimeoutExpired:
            dash.kill()
            dash.wait()
        log.close()
