# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard command-line options and startup records, with the server stubbed out."""
import json
import os
import platform
import time
from argparse import Namespace
from urllib.parse import parse_qs, urlsplit

import pytest

from celeris import catalogdb, dashboards, selfupdate, startinfo, webapp
from celeris.project import Project


def test_reuse_reports_that_an_explicit_project_was_not_opened(tmp_path, monkeypatch, capsys):
    a, b = (Project(str(tmp_path / name)) for name in ("a", "b"))
    dashboard = dict(pid=65432, port=8765, base="http://127.0.0.1:8765", project=a.root)
    monkeypatch.setattr(dashboards, "records_problem", lambda: "")
    monkeypatch.setattr(dashboards, "running", lambda: [dashboard])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    opened = []
    monkeypatch.setattr("celeris.webapp_start._open_in_browser", lambda *args, **kwargs: opened.append(args) or True)

    code = webapp._hand_over(Namespace(port=8765, project=b.root, open_browser=True, replace=False, page="/project"),
                             "", b.root, "http", prompt=lambda q: "n")

    assert code == 1
    assert opened == []
    assert b.root in capsys.readouterr().out


def test_reuse_targets_an_explicit_project_already_served(tmp_path, monkeypatch):
    a, b = (Project(str(tmp_path / name)) for name in ("a", "b"))
    dashboard = dict(pid=65432, port=8765, base="http://127.0.0.1:8765", project=a.root, projects=[b.root, a.root])
    monkeypatch.setattr(dashboards, "records_problem", lambda: "")
    monkeypatch.setattr(dashboards, "running", lambda: [dashboard])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    monkeypatch.setattr(startinfo, "has_screen", lambda: True)
    opened = []
    monkeypatch.setattr("celeris.webapp_start._open_in_browser", lambda base, password, page, **kw: opened.append(page) or True)
    args = Namespace(port=8765, project=b.root, open_browser=True, replace=False, page="/project#1")

    assert webapp._hand_over(args, "", b.root, "http", prompt=lambda q: "n") == 0
    page, = map(urlsplit, opened)
    assert page.path == "/project" and page.fragment == "1"
    assert parse_qs(page.query) == {"project": [b.root]}


def test_supervised_reuse_allows_the_project_inferred_from_cwd(tmp_path, monkeypatch, simulated_dashboard_launch):
    a, b = (Project(str(tmp_path / name)) for name in ("a", "b"))
    monkeypatch.chdir(b.root)
    dashboard = dict(pid=65432, port=8765, base="http://127.0.0.1:8765", project=a.root)
    monkeypatch.setattr(dashboards, "records_problem", lambda: "")
    monkeypatch.setattr(dashboards, "running", lambda: [dashboard])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    monkeypatch.setattr(selfupdate, "needs_supervisor", lambda: True)
    monkeypatch.delenv(selfupdate.RESTART_ENV, raising=False)
    monkeypatch.setenv("CELERIS_NONINTERACTIVE", "1")
    monkeypatch.setattr("celeris.webapp_start._open_in_browser", lambda *args, **kwargs: True)
    monkeypatch.setattr("celeris.webapp_start.free_port", lambda *args: pytest.fail("reuse must finish before choosing a port"))

    def child(cmd, env, cwd):
        with monkeypatch.context() as m:
            m.chdir(tmp_path)
            m.setattr(selfupdate, "needs_supervisor", lambda: False)
            for key, value in env.items():
                m.setenv(key, value)
            with pytest.raises(SystemExit) as e:
                webapp.main(cmd[3:])
        return e.value.code

    monkeypatch.setattr(selfupdate, "supervise", child)
    with pytest.raises(SystemExit) as e:
        simulated_dashboard_launch("--open", on_run=lambda _: pytest.fail("an existing dashboard was found"))

    assert e.value.code == 0


@pytest.fixture
def simulated_dashboard_launch(tmp_path, monkeypatch):
    import uvicorn
    from celeris import gpu, terms

    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("CELERIS_WEB_NO_PASSWORD", "1")
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv("CELERIS_BASE_URL", "")
    for key in ("PYTHONPATH", "PYTHONSAFEPATH", "CUDA_DEVICE_ORDER", webapp.LISTEN_FD_ENV):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    monkeypatch.setenv(webapp.PORT_ENV, "8765")
    monkeypatch.setenv(webapp.REPLACED_ENV, "")
    monkeypatch.setattr("celeris.webapp_start.REPLACED", set())
    monkeypatch.setattr(dashboards, "_key", [None])
    monkeypatch.setattr(dashboards, "ping", lambda *a, **kw: ("answers", None))
    monkeypatch.setattr(gpu, "host_only", lambda: None)
    monkeypatch.setattr(terms, "acknowledge", lambda accepted: None)
    monkeypatch.setattr(selfupdate, "needs_supervisor", lambda: False)
    # no "update-serving" thread: with the server stubbed nothing answers, and it asked 127.0.0.1:8765 / 8766 for 15
    # minutes after the test - in tests/test_dashboard_route_rules.py's remote-fetch sweep when that came later in the
    # worker, and a real dashboard on that port would have its commit noted good in this checkout's history
    monkeypatch.setattr(selfupdate.Updates, "_serving", lambda self, *a, **k: None)
    monkeypatch.setattr("celeris.webapp_start.free_port", lambda host, port: port)
    monkeypatch.setattr("celeris.webapp_start.listen_socket", lambda *a: object())

    def launch(*args, on_run):
        monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: on_run(self.config.app))
        return webapp.main(["--port", "8765", "--workdir", str(tmp_path / "web"), *args])

    return launch


@pytest.mark.parametrize("reuse", [False, True])
def test_headless_open_prints_the_requested_page(monkeypatch, capsys, simulated_dashboard_launch, reuse):
    dashboard = dict(pid=65432, port=8765, base="http://127.0.0.1:8765")
    monkeypatch.setattr(dashboards, "running", lambda: [dashboard] if reuse else [])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    monkeypatch.setattr(startinfo, "has_screen", lambda: False)
    opened = []
    monkeypatch.setattr("celeris.webapp_start._open_in_browser", lambda *args, **kwargs: opened.append(args) or True)
    page = "/studio?load=example#view"
    if reuse:
        with pytest.raises(SystemExit) as result:
            simulated_dashboard_launch("--open", "--page", page, on_run=lambda _: pytest.fail("started twice"))
        assert result.value.code == 0
    else:
        assert simulated_dashboard_launch("--open", "--page", page, on_run=lambda _: None) == 0
    out = capsys.readouterr().out
    assert not opened
    assert dashboard["base"] + page in out and "No screen" in out
    if not reuse:
        assert "http://localhost:8765" + page in out


def test_login_link_stays_local_when_listening_on_the_network(monkeypatch, capsys, simulated_dashboard_launch):
    from celeris import webauth
    monkeypatch.setattr(startinfo, "addresses", lambda host: dict(name="scope-pc", ips=[], ssh=None))
    monkeypatch.setattr(webauth, "resolve", lambda: ("test-password", "generated"))
    monkeypatch.setattr(webauth, "safe_to_print", lambda out: True)
    monkeypatch.setattr(webauth, "make_link", lambda *args: "example")
    assert simulated_dashboard_launch("--host", "0.0.0.0", "--page", "/studio", on_run=lambda _: None) == 0
    out = capsys.readouterr().out
    assert "http://scope-pc:8765/studio" in out
    assert "http://127.0.0.1:8765/login?token=example&next=/studio" in out
    assert "http://scope-pc:8765/login" not in out


def test_second_flag_refuses_an_already_served_project(tmp_path, monkeypatch, capsys, simulated_dashboard_launch):
    project = Project(str(tmp_path / "project"))
    running = dict(pid=65432, port=8764, base="http://127.0.0.1:8764", project=project.root)
    monkeypatch.setattr(dashboards, "running", lambda: [running])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    monkeypatch.setattr(catalogdb, "other_dashboard", lambda root: dict(running, url=running["base"] + "/project"))
    monkeypatch.setattr(catalogdb, "claim", lambda *a: (False, "taken"))
    started = []

    with pytest.raises(SystemExit) as refusal:
        simulated_dashboard_launch("--project", project.root, "--second", on_run=started.append)

    assert refusal.value.code
    assert not started
    output = capsys.readouterr()
    assert f"Open {project.root} from the Project menu in the running dashboard" in output.out + output.err
    with pytest.raises(SystemExit) as help_exit:
        webapp.main(["--help"])
    assert help_exit.value.code == 0
    assert "--second" not in capsys.readouterr().out


@pytest.mark.parametrize("replace", [False, True])
def test_macos_dashboard_start_requires_manual_stop_for_replacement(monkeypatch, capsys, replace,
                                                                    simulated_dashboard_launch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    running = dict(pid=65432, port=8765, base="http://127.0.0.1:8765")
    monkeypatch.setattr(dashboards, "running", lambda: [running])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    stopped, prompts = [], []
    monkeypatch.setattr(dashboards, "stop", lambda rec: stopped.append(rec) or False)
    monkeypatch.setattr("celeris.webapp_start._interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda question: prompts.append(question) or "n")

    with pytest.raises(SystemExit) as result:
        simulated_dashboard_launch(*(["--replace"] if replace else []), on_run=lambda _: pytest.fail("started"))

    output = capsys.readouterr()
    assert not stopped and not prompts
    assert result.value.code == (1 if replace else 0)
    assert "--replace" not in output.out + output.err
    assert "by hand" in output.out + output.err
    with pytest.raises(SystemExit) as help_exit:
        webapp.main(["--help"])
    assert help_exit.value.code == 0
    assert "--replace" not in capsys.readouterr().out


def test_https_start_records_https_project_owner(tmp_path, simulated_dashboard_launch):
    p = Project(str(tmp_path / "project"))

    def assert_owner(_app):
        assert catalogdb.owner(p.root)["url"] == "https://127.0.0.1:8765/project"

    assert simulated_dashboard_launch("--project", p.root, "--ssl-certfile", "test-cert.pem",
                                      "--ssl-keyfile", "test-key.pem", on_run=assert_owner) == 0


def test_replacing_dashboard_migrates_legacy_served_record(tmp_path, monkeypatch, simulated_dashboard_launch):
    from celeris import winacl

    p = Project(str(tmp_path / "project"))
    p.set_status(p.new_job("Class2D", {}, [], "waits"), "waiting")
    workdir = tmp_path / "web"
    workdir.mkdir()
    old = dict(pid=65432, port=8765, base="http://127.0.0.1:8765", key="test-key",
               workdir=str(workdir), project=p.root, time=time.time() - 10)
    process_record = dashboards.record_path(8765)
    with open(process_record, "w", encoding="utf-8") as f:
        json.dump(old, f)
    assert winacl.protect(process_record)
    legacy = workdir / "served-8765.json"
    legacy.write_text(json.dumps(dict(pid=old["pid"], projects=[p.root], clean=True, time=time.time())),
                      encoding="utf-8")
    monkeypatch.setattr(dashboards, "running", lambda: [old])
    monkeypatch.setattr(dashboards, "verify", lambda rec: "answers")
    monkeypatch.setattr(dashboards, "supports_replace", lambda: True)

    def stop(rec):
        os.unlink(process_record)
        return True

    def assert_recovered(app):
        assert set(app.state.serving) == {p.root}
        with open(workdir / f"served-{dashboards._host_tag()}-8765.json", encoding="utf-8") as f:
            assert json.load(f)["projects"] == [p.root]

    monkeypatch.setattr(dashboards, "stop", stop)
    assert simulated_dashboard_launch("--replace", on_run=assert_recovered) == 0


def test_supervised_child_receives_the_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr(selfupdate, "needs_supervisor", lambda: True)
    monkeypatch.delenv(selfupdate.RESTART_ENV, raising=False)
    observed = []
    monkeypatch.setattr(selfupdate, "supervise", lambda cmd, env, cwd: observed.extend(cmd) or 0)

    with pytest.raises(SystemExit) as e:
        webapp.main(["--workdir", str(tmp_path), "--base-url", "/the/path"])

    assert e.value.code == 0
    assert "--base-url" in observed
    assert observed[observed.index("--base-url") + 1] == "/the/path"


def test_crashed_dashboard_migrates_legacy_served_record_on_fallback_port(
        tmp_path, monkeypatch, simulated_dashboard_launch):
    from celeris import winacl

    project = Project(str(tmp_path / "project"))
    project.set_status(project.new_job("Class2D", {}, [], "waits"), "queued")
    workdir = tmp_path / "web"
    workdir.mkdir()
    old = dict(pid=65432, port=8766, base="http://127.0.0.1:8766", key="test-key",
               workdir=str(workdir), project=project.root, time=time.time() - 10)
    process_record = dashboards.record_path(8766)
    with open(process_record, "w", encoding="utf-8") as f:
        json.dump(old, f)
    assert winacl.protect(process_record)
    (workdir / "served-8766.json").write_text(
        json.dumps(dict(pid=old["pid"], projects=[project.root], clean=False, time=time.time())), encoding="utf-8")
    monkeypatch.setattr(dashboards, "_alive", lambda rec: False)
    monkeypatch.setattr("celeris.webapp_start.free_port", lambda host, port: 8766)

    def assert_recovered(app):
        assert set(app.state.serving) == {project.root}

    assert simulated_dashboard_launch(on_run=assert_recovered) == 0
