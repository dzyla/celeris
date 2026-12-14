# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard recovery on two hosts with a shared work directory."""
import json

import pytest

from celeris import webapp
from celeris.project import Project


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")


@pytest.mark.parametrize("legacy_host, restore", [("other-host", False), ("this-host", True), (None, False)])
def test_legacy_recovery_only_restores_projects_from_this_host(tmp_path, monkeypatch, legacy_host, restore):
    monkeypatch.setattr(webapp.socket, "gethostname", lambda: "this-host")
    p = Project(str(tmp_path / "project"))
    job = p.new_job("Class2D", {}, [], "waits")
    p.set_status(job, "queued")
    workdir = tmp_path / "web"
    workdir.mkdir()
    legacy = dict(projects=[p.root], clean=False)
    if legacy_host is not None:
        legacy["host"] = legacy_host
    (workdir / "served-8765.json").write_text(json.dumps(legacy), encoding="utf-8")

    app = webapp.create(str(workdir), port=8765)

    assert set(app.state.serving) == ({p.root} if restore else set())


def test_dashboard_recovery_files_coexist_on_a_shared_home(tmp_path, monkeypatch):
    for host in ("host-a", "host-b"):
        monkeypatch.setattr(webapp.socket, "gethostname", lambda: host)
        webapp.create(str(tmp_path), port=8765)
        webapp.stop_background()

    assert {path.name for path in tmp_path.glob("served-*.json")} == {"served-host-a-8765.json", "served-host-b-8765.json"}
