# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""AI agents in the audit trail (audit.agent_info, docs/audit-trail.md "AI agents"): an MCP session's clientInfo and
identify() reach every entry and the jobs' requested_by; a python api process started by Claude Code (CLAUDECODE) is
recorded as Claude Code; a dashboard request is a person's even when an agent launched the dashboard; the chain verifies
with old (agent-less) and new entries; filters and exports carry the fields; a token-like environment variable never
reaches the catalog or a job's params. CPU only.

    CELERIS_DEVICE=cpu pytest -q tests/test_audit_agents.py
"""
import asyncio
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from celeris import audit
from celeris.project import Project

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SECRETS = {"CLAUDE_CODE_MESSAGING_TOKEN": "tok-SECRET-4f1e9a", "ANTHROPIC_API_KEY": "sk-ant-SECRET-77c2",
           "CLAUDE_CODE_MESSAGING_SOCKET": "/tmp/SECRET-sock-91", "GITHUB_TOKEN": "ghp_SECRET0b3d",
           "OPENAI_API_KEY": "sk-SECRET-openai-5e"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(audit.AGENT_ENV) + list(SECRETS):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(audit, "_default", dict(frontend="python"))
    monkeypatch.setattr(audit, "_mcp_client", {})
    monkeypatch.setattr(audit, "_declared", {})
    monkeypatch.setenv("CELERIS_AUDIT_HASH", "off")
    monkeypatch.delenv("CELERIS_WEB_PASSWORD", raising=False)
    monkeypatch.delenv("CELERIS_WEB_PASSWORD_FILE", raising=False)


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if k not in audit.AGENT_ENV and k not in SECRETS}
    env.update(PYTHONPATH=REPO + os.pathsep + env.get("PYTHONPATH", ""), CELERIS_DEVICE="cpu", CELERIS_AUDIT_HASH="off")
    env.update(kw)
    return env


def test_env_allowlist_only():
    env = dict(SECRETS, CLAUDECODE="1", CLAUDE_CODE_ENTRYPOINT="cli", CLAUDE_CODE_SESSION_ID="9f1c-aa",
               AI_AGENT="claude-code_2-1-318_agent", HOME="/home/x", PATH="/bin")
    a = audit.agent_from_env(env)
    assert a == dict(name="Claude Code", entrypoint="cli", session="9f1c-aa", client="claude-code_2-1-318_agent",
                     source="env CLAUDECODE,CLAUDE_CODE_ENTRYPOINT,CLAUDE_CODE_SESSION_ID,AI_AGENT")
    assert not any(s in json.dumps(a) for s in SECRETS.values())
    assert audit.agent_from_env(dict(GEMINI_CLI="1"))["name"] == "Gemini CLI"
    assert audit.agent_from_env(dict(CODEX_SANDBOX_NETWORK_DISABLED="1"))["name"] == "Codex"
    assert audit.agent_from_env(dict(CLAUDECODE="0")) == {} and audit.agent_from_env({}) == {}
    m = audit.agent_from_env(dict(CELERIS_AGENT="my agent", CELERIS_AGENT_MODEL="model<script>;`x`" + "y" * 200))
    assert m["declared"] and m["name"] == "my agent" and m["model"].startswith("modelscriptxy") and len(m["model"]) == 80


def test_frontends_that_act_for_people(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    for fe in ("dashboard", "queue", "cluster", "integrity"):
        assert audit.agent_info(fe) == {}
    for fe in ("python", "api", "cli", "mcp"):
        assert audit.agent_info(fe)["name"] == "Claude Code"


def _movies(d, n=2):
    from celeris.maputil import write_mrc
    os.makedirs(d, exist_ok=True)
    for i in range(n):
        write_mrc(os.path.join(d, f"m{i}.mrc"), np.zeros((3, 32, 32), np.float32), 1.0)
    return os.path.join(d, "*.mrc")


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_mcp_session_client_info_and_identify(tmp_path, monkeypatch, mode):
    pytest.importorskip("mcp")
    from mcp import Client
    from mcp.types import Implementation
    from celeris import mcp_server
    monkeypatch.setattr(mcp_server, "_project", None)
    audit.set_default("mcp")
    pat = _movies(str(tmp_path / "movies"))
    root = str(tmp_path / "prj")

    async def run():
        async with Client(mcp_server.server, client_info=Implementation(name="claude-code", version="2.1.312"),
                          mode=mode) as c:
            await c.call_tool("project_open", {"path": root})
            r = await c.call_tool("identify", {"model": "claude-opus-5-5", "session": "sess-42", "note": "test run"})
            assert json.loads(r.content[0].text)["agent"]["model"] == "claude-opus-5-5"
            await c.call_tool("import_movies", {"pattern": pat})
            r = await c.call_tool("audit_log", {"limit": 50})
            return json.loads(r.content[0].text)
    log = asyncio.run(run())
    prj = Project(root)
    es = audit.entries(prj)
    first = es[0]
    assert first["action"] == "project.created" and first["actor"]["frontend"] == "mcp"
    assert first["actor"]["agent"] == dict(name="Claude Code", client="claude-code 2.1.312", source="mcp clientInfo")
    made = next(e for e in es if e["action"] == "job.made")
    ag = made["actor"]["agent"]
    assert ag["name"] == "Claude Code" and ag["client"] == "claude-code 2.1.312" and ag["model"] == "claude-opus-5-5"
    assert ag["session"] == "sess-42" and ag["declared"] is True and "identify" in ag["source"]
    rb = prj.job(1).params["requested_by"]
    assert rb["frontend"] == "mcp" and rb["agent"] == dict(name="Claude Code", model="claude-opus-5-5", session="sess-42",
                                                           client="claude-code 2.1.312", declared=True)
    assert any(e["actor"].get("agent") for e in log["entries"])
    assert audit.verify(prj)["ok"]


def test_api_process_started_by_claude_code(tmp_path):
    """A python script an agent runs from its shell (cel.open): Claude Code from CLAUDECODE / its session id; the
    secrets in the same environment reach neither the catalog nor any file of the project."""
    root = str(tmp_path / "prj")
    code = ("import celeris as cel; p = cel.open(%r, create=True); j = p.store.new_job('Sharpen', {}, [], 'by agent'); "
            "p.store.set_status(j, 'finished')" % root)
    env = _env(CLAUDECODE="1", CLAUDE_CODE_ENTRYPOINT="cli", CLAUDE_CODE_SESSION_ID="0b9e-5c", ANTHROPIC_MODEL="claude-opus-5-5",
               **SECRETS)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, cwd=str(tmp_path), timeout=180)
    prj = Project(root)
    made = next(e for e in audit.entries(prj) if e["action"] == "job.made")
    assert made["actor"]["frontend"] == "api"
    assert made["actor"]["agent"] == dict(name="Claude Code", entrypoint="cli", session="0b9e-5c", model="claude-opus-5-5",
                                          source="env CLAUDECODE,CLAUDE_CODE_ENTRYPOINT,CLAUDE_CODE_SESSION_ID,ANTHROPIC_MODEL")
    assert prj.job(1).params["requested_by"]["agent"] == dict(name="Claude Code", model="claude-opus-5-5", session="0b9e-5c")
    found = []
    for d, _, fs in os.walk(root):
        for f in fs:
            with open(os.path.join(d, f), "rb") as fh:
                data = fh.read()
            found += [(f, k) for k, v in SECRETS.items() if v.encode() in data]
    assert not found, found
    # a person's script (no agent variables): no agent
    subprocess.run([sys.executable, "-c", code.replace("by agent", "by hand")], env=_env(), check=True, timeout=180)
    last = [e for e in audit.entries(Project(root)) if e["action"] == "job.made"][-1]
    assert "agent" not in last["actor"] and "agent" not in Project(root).job(2).params["requested_by"]
    assert audit.verify(Project(root))["ok"]


def test_dashboard_request_is_a_person_and_filters_export(tmp_path, monkeypatch):
    """A dashboard launched from an agent's shell: its requests are still the people's; the agent filter, the list's
    agents and the CSV / JSON export carry the fields; the chain (old entries without agent, new ones with) verifies."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "prj"))
    prj.new_job("Sharpen", {}, [], "before agents")              # (an entry as every older one: no agent)
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CELERIS_AGENT_MODEL", "claude-opus-5-5")
    audit.set_default("api")
    prj.new_job("Sharpen", {}, [], "by agent")                   # an api call from the agent's process
    c = TestClient(webapp.create(str(tmp_path / "wd"), prj.root))
    r = c.post("/api/project/upload?kind=model&name=x.pdb", content=b"ATOM\n", headers={"X-Celeris-Project": prj.root})
    assert r.status_code == 200, r.text
    up = next(e for e in audit.entries(prj) if e["action"] == "import.upload")
    assert up["actor"]["frontend"] == "dashboard" and "agent" not in up["actor"]
    h = {"X-Celeris-Project": prj.root}
    d = c.get("/api/project/audit?agent=agents", headers=h).json()
    assert d["entries"] and all(e["actor"].get("agent") for e in d["entries"]) and d["agents"] == ["Claude Code"]
    p = c.get("/api/project/audit?agent=people", headers=h).json()
    assert p["entries"] and not any(e["actor"].get("agent") for e in p["entries"])
    n = c.get("/api/project/audit?agent=Claude Code", headers=h).json()
    assert len(n["entries"]) == len(d["entries"])
    jobs = c.get("/api/project", headers=h).json()["jobs"]
    by = {j["label"]: j for j in jobs}
    assert by["by_agent"]["agent"] == "Claude Code" and "model claude-opus-5-5" in by["by_agent"]["agent_text"]
    assert "agent" not in by["before_agents"]
    csv = c.post("/api/project/audit/export", json={"format": "csv", "agent": "agents"}, headers=h).text
    head = csv.splitlines()[0].split(",")
    assert head[10:15] == ["agent", "agent_model", "agent_client", "agent_session", "agent_source"]
    row = csv.splitlines()[1].split(",")
    assert row[10] == "Claude Code" and row[11] == "claude-opus-5-5"
    js = json.loads(c.post("/api/project/audit/export", json={"format": "json"}, headers=h).text)
    assert any(e["actor"].get("agent", {}).get("model") == "claude-opus-5-5" for e in js["entries"])
    v = audit.verify(prj)
    assert v["ok"], v["problems"]


def test_mcp_tool_names_unique():
    """Two @server.tool functions of one name: the second is dropped without an error (job_report was, for 11 days)."""
    import collections
    import pathlib
    import re
    src = (pathlib.Path(__file__).parent.parent / "celeris" / "mcp_server.py").read_text(encoding="utf-8")
    names = re.findall(r"@server\.tool\(\)\s*\n(?:async\s+)?def (\w+)", src)
    assert len(names) > 50
    assert [n for n, c in collections.Counter(names).items() if c > 1] == []
