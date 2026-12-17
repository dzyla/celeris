# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The administrator's machine-wide configuration (siteconfig.py, docs/admin-config.md): the file read from a temporary place
(siteconfig._TEST_PATH, a module constant - never an environment variable), its policy keys failing closed, the precedence of
locked / user / admin default settings, the update policy over every update path (no git contact with the update source under
"off", "notify" checks but never applies), the routes' 403 and the other policy keys (downloads, clusters, dashboard password,
MCP). CPU only; no network: the remote is a local folder, and every way out is patched to fail the test if used.

    pytest -q tests/test_siteconfig.py
"""
from __future__ import annotations

import io
import json
import os
import socket
import urllib.request

import pytest

from celeris import _rescue, lanes, netssl, siteconfig
from celeris import selfupdate as su
from test_selfupdate import Repo, flow, g, repo  # noqa: F401

H = {"X-Celeris-Update": "1"}
REMOTE_GIT = ("ls-remote", "fetch", "pull", "clone", "push")


@pytest.fixture(autouse=True)
def _environment_back():
    """siteconfig.apply writes os.environ itself (every child process sees the admin's settings): each test gets the
    environment back as it found it, so no setting reaches the tests that run after this file."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)
    siteconfig._CACHE.clear()


@pytest.fixture
def safe_dir(tmp_path):
    """A folder whose every parent the chain check accepts, here and in the child processes some tests start: under /tmp
    (root's, sticky) on POSIX, as an administrator's /etc is. tmp_path can lie under a work folder others may write (a
    test run with TMPDIR on a shared disk), which the check rightly refuses."""
    if os.name == "nt" or not os.path.isdir("/tmp"):
        yield tmp_path
        return
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="celeris-siteconfig-", dir="/tmp")
    try:
        yield __import__("pathlib").Path(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def admin(tmp_path, safe_dir, monkeypatch):
    """write(text): the administrator's file, root-like (0644 in a 0755 folder) and owned by an account the test trusts."""
    d = safe_dir / "etc-celeris"
    d.mkdir()
    os.chmod(d, 0o755)
    f = d / "celeris.yaml"
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(f))
    monkeypatch.setattr(siteconfig, "_WINDOWS", False)   # (the Windows owner / ACL check: its own tests, with mocked ACLs)
    if hasattr(os, "getuid"):
        monkeypatch.setattr(siteconfig, "TRUSTED_UIDS", (0, os.getuid()))
    monkeypatch.delenv(siteconfig.UPDATES_ENV, raising=False)
    monkeypatch.delenv(siteconfig.APPLIED_ENV, raising=False)
    for k in ("CELERIS_UPDATE_CHECK", "CELERIS_UPDATE_AUTO", "CELERIS_UPDATE_REQUESTS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))

    def write(text: str):
        f.write_text(text, encoding="utf-8")
        os.chmod(f, 0o644)
        siteconfig._CACHE.clear()
        return f
    return write


@pytest.fixture
def no_network(monkeypatch):
    """Every remote git command, every urlopen and every socket connection to a non-loopback address fails the test;
    returns the list of what was tried (it must stay empty)."""
    tried = []
    real_run = su._run

    def run(cmd, *a, **kw):
        if cmd and cmd[0] == "git" and any(x in cmd for x in REMOTE_GIT):
            tried.append(cmd)
            raise AssertionError(f"git contacted a remote: {cmd}")
        return real_run(cmd, *a, **kw)

    def urlopen(*a, **kw):
        tried.append(("urlopen", a))
        raise AssertionError("urlopen called")
    real_connect = socket.socket.connect

    def connect(self, addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost") and self.family in (socket.AF_INET, socket.AF_INET6):
            tried.append(("connect", addr))
            raise AssertionError(f"a socket to {addr}")
        return real_connect(self, addr)
    rescue_run = _rescue.run

    def rrun(cmd, *a, **kw):
        if cmd and cmd[0] == "git" and any(x in cmd for x in REMOTE_GIT):
            tried.append(cmd)
            raise AssertionError(f"_rescue's git contacted a remote: {cmd}")
        return rescue_run(cmd, *a, **kw)
    monkeypatch.setattr(su, "_run", run)
    monkeypatch.setattr(_rescue, "run", rrun)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(socket.socket, "connect", connect)
    return tried


# ------------------------------------------------------------------------------------------------- reading the file
def test_no_file_is_today_behaviour(admin):
    for k, (vals, default, closed) in siteconfig.POLICY.items():
        p = siteconfig.policy(k)
        assert p["value"] == default and p["by"] == "" and p["text"] == ""
    assert siteconfig.may_check_updates() and siteconfig.may_apply_updates()


def test_the_file_is_parsed_and_its_location_is_not_an_environment_setting(admin, monkeypatch):
    admin("# IT\nupdates: notify   # check only\ndownloads: off\ncontact: \"IT desk # 1234\"\n\ndefaults:\n"
          "  CELERIS_VRAM_GB: 20\n  local.scratch: /scratch/x\nlocked:\n  CELERIS_GPU_LOCKS: /var/lib/l\n  local.update_auto: false\n")
    f = siteconfig.read_file()
    assert not f["problem"] and f["policy"]["updates"] == "notify" and f["policy"]["downloads"] == "off"
    assert f["policy"]["clusters"] == "allowed" and f["contact"] == "IT desk # 1234"
    assert f["defaults"] == {"CELERIS_VRAM_GB": "20", "local.scratch": "/scratch/x"}
    assert f["locked"] == {"local.gpu_locks": "/var/lib/l", "local.update_auto": False}     # (its lanes.yaml twin)
    assert "IT desk # 1234" in siteconfig.policy("updates")["text"]
    assert siteconfig.parse("defaults:\n  CELERIS_SCRATCH: /s\n")["defaults"] == {"local.scratch": "/s"}   # (its lanes.yaml twin)
    for name in ("CELERIS_CONFIG_DIR", "CELERIS_SITE_CONFIG", "ProgramData", "CELERIS_ADMIN"):      # nothing moves the file
        monkeypatch.setenv(name, "/tmp/elsewhere")
    assert siteconfig.system_path() in ("/etc/celeris/celeris.yaml", "/Library/Application Support/Celeris/celeris.yaml") \
        or siteconfig.system_path().endswith("\\Celeris\\celeris.yaml")
    assert siteconfig.system_path("win32") == "C:\\ProgramData\\Celeris\\celeris.yaml"


@pytest.mark.parametrize("text", [
    "updates: of\n", "updates: off\nupdates: allowed\n", "update: off\n", "updates off\n", "  updates: off\n",
    "defaults:\n  PATH: /x\n", "locked:\n  CELERIS_WEB_RESTART: x\n", "locked:\n  local.nothing: 1\n", "locked:\n  local.update_auto: maybe\n",
    "updates: 'off\n", b"\xff\xfeupdates: allowed\n", "defaults: x\n", "defaults:\n  CELERIS_X:\n",
    "locked:\n  CELERIS_AUDIT_HASH: on\x00off\n", "updates: off\x85updates: allowed\n",
    "locked:\n  CELERIS_X: [1, 2\n", "defaults:\n  local.scratch_gb: nan\n", "defaults:\n  local.scratch_gb: inf\n"])
def test_a_file_that_cannot_be_used_fails_closed(admin, text):
    f = admin("updates: allowed\n")
    if isinstance(text, bytes):
        f.write_bytes(text)
        siteconfig._CACHE.clear()
    else:
        admin(text)
    got = siteconfig.read_file()
    assert got["problem"], text
    for k, (vals, default, closed) in siteconfig.POLICY.items():
        assert siteconfig.policy(k)["value"] == closed and siteconfig.policy(k)["by"] == "closed"
    assert siteconfig.env_plan() == ({}, {})            # (defaults and locks of a broken file are not applied)
    assert not siteconfig.may_check_updates()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="owners and modes: Linux and macOS")
def test_a_file_others_could_change_fails_closed(admin, monkeypatch):
    f = admin("updates: allowed\nclusters: allowed\n")
    os.chmod(f, 0o664)                                  # group-writable
    siteconfig._CACHE.clear()
    assert "other accounts" in siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    os.chmod(f, 0o644)
    os.chmod(f.parent, 0o777)                           # its folder writable by everyone: the file can be replaced
    siteconfig._CACHE.clear()
    assert siteconfig.value("clusters") == "off"
    os.chmod(f.parent, 0o755)
    monkeypatch.setattr(siteconfig, "TRUSTED_UIDS", (0,))   # owned by an ordinary account (this one), not root
    siteconfig._CACHE.clear()
    assert "not to root" in siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    f.unlink()                                          # (no file in a folder another account owns: it may have removed it)
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="needs an account that cannot read the file")
def test_an_unreadable_file_fails_closed(admin):
    f = admin("updates: allowed\n")
    os.chmod(f, 0o000)
    siteconfig._CACHE.clear()
    try:
        assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off" and siteconfig.value("mcp") == "off"
    finally:
        os.chmod(f, 0o644)


def test_the_environment_tightens_updates_never_loosens(admin, monkeypatch):
    admin("updates: notify\n")
    monkeypatch.setenv("CELERIS_UPDATES", "allowed")
    assert siteconfig.value("updates") == "notify"
    monkeypatch.setenv("CELERIS_UPDATES", "off")
    p = siteconfig.policy("updates")
    assert p["value"] == "off" and p["by"] == "env"
    monkeypatch.setenv("CELERIS_UPDATES", "whatever")
    assert siteconfig.value("updates") == "off"
    admin("updates: off\n")
    for v in ("allowed", "notify", "on", "1", ""):
        monkeypatch.setenv("CELERIS_UPDATES", v)
        assert siteconfig.value("updates") == "off"
    for name in ("CELERIS_UPDATE_CHECK", "CELERIS_UPDATE_AUTO", "CELERIS_UPDATE_REQUESTS"):
        monkeypatch.setenv(name, "1")
    assert su.check_setting() == (False, "policy") and su.auto_setting() == (False, "policy")
    assert su.requests_setting() == (False, "policy")
    with pytest.raises(ValueError):                     # (the administrator's own settings cannot be set as defaults)
        siteconfig.parse("locked:\n  CELERIS_UPDATES: allowed\n")


# ------------------------------------------------------------------------------------------------- precedence
def test_precedence_locked_over_user_over_default(admin):
    admin("defaults:\n  CELERIS_VRAM_GB: 20\n  CELERIS_JOBS_PER_GPU: 2\nlocked:\n  CELERIS_GPU_LOCKS: /var/lib/l\n")
    env = {"CELERIS_VRAM_GB": "8", "CELERIS_GPU_LOCKS": "off"}
    r = siteconfig.apply_env(env)
    assert env["CELERIS_VRAM_GB"] == "8"                # the user's own over the admin default
    assert env["CELERIS_JOBS_PER_GPU"] == "2"           # the admin default where the user has none
    assert env["CELERIS_GPU_LOCKS"] == "/var/lib/l"     # locked over the user's
    assert r["user"]["CELERIS_GPU_LOCKS"] == "off"
    rep = {x["name"]: x for x in siteconfig.report({}, environ=env)["settings"]}
    assert rep["CELERIS_GPU_LOCKS"]["source"] == "admin locked" and "'off' is not used" in rep["CELERIS_GPU_LOCKS"]["note"]
    assert rep["CELERIS_JOBS_PER_GPU"]["source"] == "admin default"
    assert rep["CELERIS_VRAM_GB"]["source"] == "user environment"
    # a child process (a job, a restarted dashboard) inherits env: applied again it gives the same, and follows a new file
    child = dict(env)
    siteconfig.apply_env(child)
    assert child["CELERIS_GPU_LOCKS"] == "/var/lib/l" and child["CELERIS_JOBS_PER_GPU"] == "2" and child["CELERIS_VRAM_GB"] == "8"
    admin("defaults:\n  CELERIS_JOBS_PER_GPU: 3\n")      # the lock lifted, the default changed
    siteconfig.apply_env(child)
    assert child["CELERIS_GPU_LOCKS"] == "off"          # the user's own value is back
    assert child["CELERIS_JOBS_PER_GPU"] == "3" and child["CELERIS_VRAM_GB"] == "8"
    admin("")
    siteconfig.apply_env(child)
    assert "CELERIS_JOBS_PER_GPU" not in child and siteconfig.APPLIED_ENV not in child


def test_lanes_yaml_local_keys_under_the_admin(admin, tmp_path):
    import yaml
    (tmp_path / "lanes.yaml").write_text(yaml.safe_dump({"local": {"scratch": "/mine", "update_auto": True}}))
    admin("defaults:\n  local.scratch: /site\n  local.scratch_gb: 300\n")
    assert lanes.local_settings() == dict(scratch="/mine", scratch_gb=300.0)      # user file > admin default
    assert lanes.local_value("update_auto") is True
    admin("locked:\n  local.update_auto: false\n  local.scratch: /site\n")
    assert lanes.local_value("update_auto") is False and lanes.local_settings()["scratch"] == "/site"
    with pytest.raises(lanes.LaneError, match="administrator"):
        lanes.save_local_value("update_auto", True)
    with pytest.raises(lanes.LaneError, match="administrator"):
        lanes.save_local(dict(scratch="/other", scratch_gb=1))
    env = {"CELERIS_UPDATE_AUTO": "1", "CELERIS_SCRATCH": "/mine-env"}      # the environment twins are locked too
    siteconfig.apply_env(env)
    assert env["CELERIS_UPDATE_AUTO"] == "0" and env["CELERIS_SCRATCH"] == "/site"


def test_a_user_cannot_loosen_a_lock_through_env_or_files(admin, tmp_path, monkeypatch):
    import yaml
    admin("updates: allowed\nlocked:\n  local.update_requests: false\n")
    (tmp_path / "lanes.yaml").write_text(yaml.safe_dump({"local": {"update_requests": True}}))
    env = {"CELERIS_UPDATE_REQUESTS": "1"}
    siteconfig.apply_env(env)
    monkeypatch.setenv("CELERIS_UPDATE_REQUESTS", env["CELERIS_UPDATE_REQUESTS"])
    assert su.requests_setting()[0] is False            # the user's environment and lanes.yaml both said yes
    for forged in (dict(set={"CELERIS_UPDATE_REQUESTS": "0"}, user={"CELERIS_UPDATE_REQUESTS": "1"}),
                   dict(set={"CELERIS_UPDATE_REQUESTS": "1"}, user={})):              # a marker written by the user
        env2 = {"CELERIS_UPDATE_REQUESTS": "1", siteconfig.APPLIED_ENV: json.dumps(forged)}
        siteconfig.apply_env(env2)
        assert env2["CELERIS_UPDATE_REQUESTS"] == "0"


def test_secrets_are_not_shown(admin):
    admin("")
    rep = siteconfig.report({}, environ={"CELERIS_WEB_PASSWORD": "hunter2", "CELERIS_VRAM_GB": "8"})
    rows = {r["name"]: r for r in rep["settings"]}
    assert rows["CELERIS_WEB_PASSWORD"]["value"] == "(set)" and "hunter2" not in json.dumps(rep)


def test_celeris_config_cli(admin, capsys):
    admin("updates: off\ncontact: IT\ndefaults:\n  CELERIS_NOT_A_SETTING_XYZ: 1\n")
    assert siteconfig.cli([]) == 0
    out = capsys.readouterr().out
    assert "updates              off        admin locked" in out and "CELERIS_NOT_A_SETTING_XYZ" in out
    assert "is not read by this version" in out
    admin("updates: maybe\n")
    assert siteconfig.cli(["--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["file"]["problem"] and {p["key"]: p["value"] for p in d["policy"]}["updates"] == "off"


# ------------------------------------------------------------------------------------------------- updates: off
def test_off_no_contact_from_check_loop_or_cli(admin, repo, monkeypatch, no_network, capsys):  # noqa: F811
    monkeypatch.setattr(su, "package_root", lambda: repo.clone)
    repo.push()
    admin("updates: off\n")
    i = su.install(repo.clone)
    r = su.check(i)
    assert r["state"] == "policy" and "administrator" in r["error"]
    assert su.pull(i)[0] is False and su._git(repo.clone, "fetch", "origin", remote=True)[0] == 1
    u = su.Updates(str(repo.clone + "-w"))
    assert u.check_now()["state"] == "policy" and u.auto_tick() == "off"
    assert "administrator" in u.button_refused(i) and not u.begin()[0]
    p = u.payload(detail=True)
    assert p["policy"]["managed"] and p["policy"]["level"] == "off" and p["check"] == dict(on=False, off_by="policy")
    assert su.cli(["--check"]) == 1 and su.cli(["--yes"]) == 1
    assert "administrator" in capsys.readouterr().out
    res = su.request_update(check_only=True)
    assert res["status"] == "refused" and "administrator" in res["message"]
    assert su.cli_update([]) == 1
    assert su._latest_release() == (0, {})              # (netssl refuses the release API: "cannot check")
    assert _rescue.main(["--root", repo.clone, "latest"]) == 1
    assert "administrator" in capsys.readouterr().out
    assert repo.head() != g(repo.up, "rev-parse", "HEAD")   # nothing pulled
    assert no_network == []


def test_off_routes_refuse_with_403_and_restart_onto_new_code(admin, flow, monkeypatch, no_network):  # noqa: F811
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    admin("updates: off\n")
    c = TestClient(webapp.create(w))
    for path, body in (("/check", {}), ("/run", {"confirm": True}), ("/run", {"confirm": True, "by": "cli"}),
                       ("/setting", {"check": True}), ("/setting", {"auto": True}), ("/setting", {"requests": True})):
        r = c.post("/api/project/update" + path, json=body, headers=H)
        assert r.status_code == 403 and "administrator" in r.json()["detail"], (path, body, r.text)
    assert c.post("/api/project/update/setting", json={"auto": False}, headers=H).status_code == 200   # turning off: fine
    up = c.app.state.updates
    monkeypatch.setattr(up, "code_state", lambda inst, max_age=None: dict(commit_moved=True, n_files=0, files=[], running="", head="",
                                                            loaded=[], n_loaded=0, digest=""))
    r = c.post("/api/project/update/restart", json={"confirm": True}, headers=H)
    assert r.status_code == 403 and "code on disk differs" in r.json()["detail"]
    d = c.get("/api/project/update").json()
    assert d["policy"]["managed"] and "administrator" in d["no_button"]
    assert not done and no_network == []


# ------------------------------------------------------------------------------------------------- updates: notify
def test_notify_checks_but_never_applies(admin, flow, monkeypatch, capsys):  # noqa: F811
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    admin("updates: notify\n")
    new = repo.push()
    i = su.install(repo.clone)
    assert su.check(i)["state"] == "behind"            # the check is allowed (a local bare remote here)
    pulled = []
    monkeypatch.setattr(su, "_git", (lambda real: lambda root, *a, **kw: (pulled.append(a), real(root, *a, **kw))[1]
                                     if "pull" in a else real(root, *a, **kw))(su._git))
    assert su.pull(i)[0] is False and not pulled
    c = TestClient(webapp.create(w))
    r = c.post("/api/project/update/check", json={}, headers=H)
    assert r.status_code == 200 and r.json()["result"]["state"] == "behind" and r.json()["notice"]["kind"] == "update"
    r = c.post("/api/project/update/run", json={"confirm": True}, headers=H)
    assert r.status_code == 403
    assert c.post("/api/project/update/setting", json={"auto": True}, headers=H).status_code == 403
    assert c.post("/api/project/update/setting", json={"check": True}, headers=H).status_code == 200
    u = su.Updates(w + "2")
    u.check_now()
    assert u.auto_tick() == "off" and not u.begin()[0]
    assert su.cli(["--check"]) == 0 and su.cli(["--yes"]) == 1
    assert _rescue.main(["--root", repo.clone, "latest"]) == 1
    assert repo.head() != new and not done and not pulled


def test_rescue_back_stays_allowed_under_off(admin, repo, capsys):  # noqa: F811
    old = repo.head()
    repo.local_commit()
    admin("updates: off\n")
    assert _rescue.main(["--root", repo.clone, "back", old]) == 0
    assert repo.head() == old


def test_rescue_refuses_when_the_policy_module_is_missing(monkeypatch):
    monkeypatch.setattr(_rescue, "_siteconfig", lambda: None)
    assert "could not be read" in _rescue.update_refused()


# ------------------------------------------------------------------------------------------------- the other policy keys
def test_downloads_off_refuses_before_any_connection(admin, no_network):
    admin("downloads: off\n")
    with pytest.raises(siteconfig.Refused) as e:
        netssl.urlopen("https://files.rcsb.org/download/1abc.cif")
    assert isinstance(e.value, OSError) and "administrator" in str(e.value)
    from celeris import empiar
    with pytest.raises(OSError):
        empiar._ftp_size("ftp://ftp.ebi.ac.uk/empiar/x")
    with pytest.raises(OSError):
        empiar.aspera_command(type("S", (), dict(ascp="ascp", aspera_rate="", aspera_key="k", aspera_user=""))(), "10001", "l", "d")
    assert no_network == []
    admin("downloads: allowed\nupdates: off\n")
    with pytest.raises(siteconfig.Refused):              # (the update check's own door: the updates key)
        netssl.urlopen("https://api.github.com/x", purpose="update")


def test_downloads_off_refuses_the_model_building_weights(admin, no_network, tmp_path, monkeypatch):
    """The model-building weights come through the same door: with downloads off nothing is fetched or written."""
    from celeris import structor
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CELERIS_STRUCTOR_URL", raising=False)
    admin("downloads: off\n")
    p = siteconfig.policy("downloads")
    assert p["value"] == "off" and p["by"] == "file"                     # (read from the file, not failing closed)
    with pytest.raises(siteconfig.Refused) as e:
        structor._download(log=lambda *a: None)
    assert e.value.key == "downloads" and "CELERIS_STRUCTOR_WEIGHTS" in str(e.value)
    assert no_network == []
    assert not (tmp_path / "cache").exists()


def test_clusters_off(admin, tmp_path):
    import yaml
    (tmp_path / "lanes.yaml").write_text(yaml.safe_dump({"lanes": [{"name": "c", "kind": "slurm"}]}))
    admin("")
    assert "c" in lanes.load()
    admin("clusters: off\n")
    assert lanes.load() == {}
    with pytest.raises(lanes.LaneError, match="administrator"):
        lanes.get(None, "c")
    with pytest.raises(lanes.LaneError, match="administrator"):
        lanes.require_approved({"name": "c"})
    with pytest.raises(lanes.LaneError, match="administrator"):
        lanes.save(None, {"name": "d", "kind": "slurm"})


def test_dashboard_password_and_network(admin, monkeypatch):
    from celeris import webapp, webauth
    monkeypatch.setenv(webauth.NO_PASSWORD_ENV, "1")
    admin("")
    assert webauth.opted_out()
    admin("dashboard_password: required\n")
    assert not webauth.opted_out()
    admin("dashboard_network: off\n")
    with pytest.raises(SystemExit, match="administrator"):
        webapp.main(["--host", "0.0.0.0", "--port", "1"])


def test_mcp_off(admin):
    pytest.importorskip("mcp")
    from celeris import mcp_server
    admin("mcp: off\n")
    with pytest.raises(SystemExit):
        mcp_server.main()


def _windows_admin() -> bool:
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:                       # noqa: BLE001
        return False


@pytest.mark.skipif(os.name == "nt" and not _windows_admin(), reason="sets a folder's owner: an administrator on Windows")
# ------------------------------------------------------------------------------------------------- the installer
def test_installer_flag_writes_or_prints_the_command(tmp_path, safe_dir, monkeypatch):
    from celeris import install_flow
    args = install_flow._parse(["--updates", "off", "--yes"])
    assert args.updates == "off"
    said = []

    class C:
        interactive, yes = False, True

        def say(self, t=""):
            said.append(t)
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(tmp_path / "none.yaml"))
    install_flow._policy_step(args, C(), None)
    assert any("sudo sh -c" in s or "powershell" in s for s in said) and not (tmp_path / "none.yaml").exists()
    target = safe_dir / "etc" / "celeris.yaml"
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: True)
    monkeypatch.setattr(siteconfig, "system_path", lambda platform=None: str(target))
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(target))
    if hasattr(os, "getuid"):
        monkeypatch.setattr(siteconfig, "TRUSTED_UIDS", (0, os.getuid()))
    assert install_flow._policy_step(args, C(), None) == "off"
    assert siteconfig.parse(target.read_text())["policy"]["updates"] == "off"
    target.write_text("updates: off\ndownloads: off\nlocked:\n  CELERIS_VRAM_GB: 10\n")
    siteconfig.write_updates("notify", target=str(target))     # an existing file keeps its other lines
    got = siteconfig.parse(target.read_text())
    assert got["policy"] == {"updates": "notify", "downloads": "off"} and got["locked"] == {"CELERIS_VRAM_GB": "10"}
    assert siteconfig.admin_command("off", "linux").startswith("sudo sh -c") and "updates: off" in siteconfig.admin_command("off", "linux")


def test_locked_update_switches_are_the_admins(admin, flow, tmp_path, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    admin("locked:\n  local.update_auto: false\n  local.update_check: false\n")
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "1")          # (as if the user's environment said so after the import)
    assert su.auto_setting() == (False, "admin") and su.check_setting() == (False, "admin")
    c = TestClient(webapp.create(w))
    r = c.post("/api/project/update/setting", json={"auto": True}, headers=H)
    assert r.status_code == 403 and "administrator" in r.json()["detail"]
    (tmp_path / "lanes.yaml").write_text("local: [broken\n")    # a broken lanes.yaml of the user's does not lift a lock
    assert lanes.local_value("update_auto") is False


def test_a_link_to_a_file_in_a_folder_others_can_write_fails_closed(admin, tmp_path):
    if not hasattr(os, "getuid"):
        pytest.skip("owners and modes: Linux and macOS")
    f = admin("updates: allowed\n")
    other = tmp_path / "open"
    other.mkdir()
    os.chmod(other, 0o777)
    real = other / "celeris.yaml"
    real.write_text("updates: allowed\n")
    os.chmod(real, 0o644)
    f.unlink()
    f.symlink_to(real)
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"


@pytest.mark.parametrize("marker", ["", "null", "[]", '{"set": true}', '{"set": {"CELERIS_AUDIT_HASH": 1}}', "{not json",
                                    '{"set": {"CELERIS_AUDIT_HASH": "off"}, "user": "x"}'])
def test_a_malformed_marker_never_lifts_a_lock(admin, marker):
    admin("locked:\n  CELERIS_AUDIT_HASH: \"on\"\n")
    env = {siteconfig.APPLIED_ENV: marker, "CELERIS_AUDIT_HASH": "off"}
    siteconfig.apply_env(env)
    assert env["CELERIS_AUDIT_HASH"] == "on"
    rows = {r["name"]: r for r in siteconfig.report({}, environ=env)["settings"]}
    assert rows["CELERIS_AUDIT_HASH"]["source"] == "admin locked"


def test_a_path_through_a_file_fails_closed(admin, monkeypatch, tmp_path):
    f = tmp_path / "plain"
    f.write_text("x")
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(f / "celeris.yaml"))     # (a file where the folder should be)
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"


def test_a_secret_never_shows_in_a_note(admin, monkeypatch):
    admin("locked:\n  CELERIS_WEB_PASSWORD: admin-pass\n")
    monkeypatch.setitem(siteconfig.USER_ENV, "CELERIS_WEB_PASSWORD", "part'of'secret")
    row = next(r for r in siteconfig.report({}, environ={})["settings"] if r["name"] == "CELERIS_WEB_PASSWORD")
    assert "secret" not in repr(row) and "admin-pass" not in repr(row) and row["value"] == "(set)"


def test_no_lazy_fetch_under_off(admin):
    admin("updates: off\n")
    assert su._git_env().get("GIT_NO_LAZY_FETCH") == "1"
    admin("updates: allowed\n")
    assert "GIT_NO_LAZY_FETCH" not in su._git_env()


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="links, owners and modes: Linux and macOS")
def test_a_missing_file_is_absent_only_where_nobody_else_could_have_removed_it(admin, tmp_path):
    f = admin("updates: off\n")
    assert siteconfig.value("updates") == "off"
    f.unlink()
    f.symlink_to(tmp_path / "nowhere.yaml")             # a link that names nothing: not "no file"
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    f.unlink()
    assert not siteconfig.read_file()["problem"] and siteconfig.value("updates") == "allowed"
    os.chmod(f.parent, 0o777)                           # a folder anybody may write: the file may have been removed
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    os.chmod(f.parent, 0o755)


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="links, owners and modes: Linux and macOS")
def test_no_celeris_folder_is_no_policy_whatever_the_folders_above(admin, tmp_path, monkeypatch):
    """No administrator made a policy: an untrusted folder above (/etc, ProgramData) does not switch anything off."""
    admin("updates: off\n")
    top = tmp_path / "open"
    top.mkdir()
    os.chmod(top, 0o777)                                # writable by everyone, and owned by an ordinary account
    monkeypatch.setattr(siteconfig, "TRUSTED_UIDS", (0,))
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(top / "celeris" / "celeris.yaml"))
    siteconfig._CACHE.clear()
    got = siteconfig.read_file()
    assert not got["exists"] and not got["problem"]
    assert all(siteconfig.policy(k)["value"] == v[1] for k, v in siteconfig.POLICY.items())
    out = io.StringIO()
    siteconfig.cli([], out=out)
    assert "no administrator's configuration on this computer" in out.getvalue()
    (top / "celeris").symlink_to(tmp_path / "nowhere")   # a link that names nothing where the folder is: closed
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    (top / "celeris").unlink()
    (top / "celeris").mkdir()                            # the folder there (this account's, not root's), no file: closed
    os.chmod(top / "celeris", 0o755)
    assert "not to root" in siteconfig.read_file()["problem"] and siteconfig.value("mcp") == "off"


def test_the_cached_policy_cannot_be_changed_by_a_caller(admin):
    admin("updates: off\n")
    siteconfig.read_file()["policy"]["updates"] = "allowed"
    assert siteconfig.value("updates") == "off"


def test_a_marker_cannot_remove_the_update_tightening(admin):
    admin("updates: notify\n")
    env = {siteconfig.UPDATES_ENV: "off", siteconfig.APPLIED_ENV: json.dumps(dict(set={siteconfig.UPDATES_ENV: "off"},
                                                                                  user={siteconfig.UPDATES_ENV: None}))}
    siteconfig.apply_env(env)
    assert env[siteconfig.UPDATES_ENV] == "off"


def test_an_inherited_socket_on_the_network_is_not_taken(admin, monkeypatch):
    from celeris import webapp
    admin("dashboard_network: off\n")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", 0))
    s.listen(1)
    port = s.getsockname()[1]
    monkeypatch.setenv(webapp.LISTEN_FD_ENV, str(s.fileno()))
    got = webapp.listen_socket("127.0.0.1", port)
    s.detach()
    try:
        assert got is None or got.getsockname()[0] == "127.0.0.1"
    finally:
        if got is not None:
            got.close()
        os.environ.pop(webapp.LISTEN_FD_ENV, None)
    with pytest.raises(SystemExit):
        webapp.main(["--host", "::ffff:0.0.0.0", "--port", "1"])


def test_locked_settings_win_at_their_readers(admin, monkeypatch):
    from celeris import exemplar, scratch, webapp
    admin("locked:\n  CELERIS_WEB_PASSWORD_FILE: /etc/celeris/pw\n  local.scratch_gb: 100\n  local.default_lane: a\n")
    with pytest.raises(SystemExit) as e:
        webapp.main(["--password-file", "/tmp/mine"])
    assert "administrator" in str(e.value)
    monkeypatch.setattr(scratch, "_config", lambda project=None: scratch.Config("/s", 5.0, "project"))
    assert scratch.config("p").gb == 100.0
    monkeypatch.setattr(lanes, "load", lambda project=None: {"a": {}, "b": {}})
    monkeypatch.setattr(lanes, "_root", lambda project: project)
    monkeypatch.setattr(lanes, "_project_json", lambda root: {"default_lane": "b"})
    assert lanes.default_lane("p") == "a"
    admin("dashboard_network: off\n")
    with pytest.raises(SystemExit):
        exemplar.serve("/nonexistent", "1", host="0.0.0.0", browser=False)


def test_mcp_server_run_is_refused_too(admin):
    pytest.importorskip("mcp")
    from celeris import mcp_server
    admin("mcp: off\n")
    with pytest.raises(SystemExit):
        mcp_server.server.run("stdio")


def test_no_transport_for_git_under_off(admin):
    admin("updates: off\n")
    env = su._git_env()
    assert env["GIT_CONFIG_KEY_0"] == "protocol.allow" and env["GIT_CONFIG_VALUE_0"] == "never"
    assert _rescue._env()["GIT_CONFIG_VALUE_0"] == "never"


def test_the_installer_leaves_an_install_from_git_to_the_administrator(admin, monkeypatch):
    from types import SimpleNamespace

    from celeris import install_flow
    admin("updates: off\n")
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)
    args = SimpleNamespace(release=False, git=None, branch=None, policy_level="off", no_auto_update=False, source=".")
    with pytest.raises(install_flow.InstallError) as e:
        install_flow._updates_step(args, None, {"source": "git", "url": "https://example.org/x.git"}, None)
    assert "administrator" in e.value.message


# ---------------------------------------------------------------------- Windows: owners and access lists (mocked ACLs)
ADMINS, SYSTEM, TI = "S-1-5-32-544", "S-1-5-18", "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
USERS, AUTH, ME = "S-1-5-32-545", "S-1-5-11", "S-1-5-21-1-2-3-1001"
FULL, READ = 0x1F01FF, 0x1200A9


def _good_acls(f: str) -> dict:
    """As on a Windows machine: the drive (TrustedInstaller's, Authenticated Users may add folders, inherit-only Modify),
    C:\\ProgramData (SYSTEM's, Users may add files and folders), the folder and file as the installer leaves them."""
    d = os.path.dirname(f)
    acls = {}
    q = d
    while True:                                           # every folder above: as the drive and ProgramData are
        acls[q] = (TI, [(0, 0, FULL, SYSTEM), (0, 0, FULL, ADMINS), (0, 0, READ, USERS), (0, 0, 0x4, AUTH),
                        (0, 0x0B, 0x1301BF, AUTH), (0, 0x02, 0x6, USERS), (0, 0x0B, FULL, "S-1-3-0")])
        up = os.path.dirname(q)
        if up == q:
            break
        q = up
    acls[d] = (ADMINS, [(0, 0x03, FULL, ADMINS), (0, 0x03, FULL, SYSTEM), (0, 0x03, READ, USERS)])
    acls[f] = (ADMINS, [(0, 0x10, FULL, ADMINS), (0, 0x10, FULL, SYSTEM), (0, 0x10, READ, USERS)])
    return acls


@pytest.fixture
def windows(admin, monkeypatch):
    """The Windows check on, its ACL reader answering from a table (path -> (owner SID, ACEs))."""
    f = admin("updates: off\n")
    acls = _good_acls(str(f))
    monkeypatch.setattr(siteconfig, "_WINDOWS", True)
    monkeypatch.setattr(siteconfig, "_win_acl", lambda q: acls[q])
    siteconfig._CACHE.clear()
    return f, acls


def test_windows_allowed_owners_and_access_lists_are_used(windows):
    f, acls = windows
    assert siteconfig.read_file()["problem"] == "" and siteconfig.value("updates") == "off"
    acls[str(f)] = (SYSTEM, acls[str(f)][1])
    acls[os.path.dirname(str(f))] = (TI, acls[os.path.dirname(str(f))][1] + [(1, 0, FULL, USERS)])   # (a deny never widens)
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] == ""


@pytest.mark.parametrize("case", ["file writable", "file wrong owner", "folder writable", "folder add file",
                                  "folder wrong owner", "folder above delete child", "folder above owner",
                                  "folder above write dac", "no dacl", "object ace", "cannot read"])
def test_windows_others_who_could_change_it_fail_closed(windows, case):
    f, acls = windows
    d, up = os.path.dirname(str(f)), os.path.dirname(os.path.dirname(str(f)))
    if case == "file writable":
        acls[str(f)][1].append((0, 0, 0x2, USERS))
    elif case == "file wrong owner":
        acls[str(f)] = (ME, acls[str(f)][1])
    elif case == "folder writable":
        acls[d][1].append((0, 0x03, 0x1301BF, AUTH))
    elif case == "folder add file":
        acls[d][1].append((0, 0, 0x2, USERS))
    elif case == "folder wrong owner":
        acls[d] = (ME, acls[d][1])
    elif case == "folder above delete child":
        acls[up][1].append((0, 0, 0x40, USERS))
    elif case == "folder above owner":
        acls[up] = (ME, acls[up][1])
    elif case == "folder above write dac":
        acls[up][1].append((0, 0, 0x40000, "S-1-1-0"))
    elif case == "no dacl":
        acls[str(f)] = (ADMINS, None)
    elif case == "object ace":
        acls[d][1].append((5, 0, READ, ""))
    elif case == "cannot read":
        acls[d] = None
    if case == "cannot read":
        siteconfig._win_acl = lambda q, _a=dict(acls): _a[q] if _a[q] is not None else (_ for _ in ()).throw(
            PermissionError(5, "Access is denied", q))
    siteconfig._CACHE.clear()
    got = siteconfig.read_file()
    assert got["problem"], case
    for k, (_, _, closed) in siteconfig.POLICY.items():
        assert siteconfig.policy(k)["value"] == closed
    assert siteconfig.env_plan() == ({}, {})


def test_windows_a_missing_file_counts_as_absent_only_in_folders_nobody_else_controls(windows, monkeypatch):
    f, acls = windows
    f.unlink()
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] == "" and siteconfig.value("updates") == "allowed"
    d = os.path.dirname(str(f))
    acls[d] = (ME, acls[d][1])                           # a folder a user made: it could have emptied it
    siteconfig._CACHE.clear()
    assert siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"
    acls[d] = (ADMINS, acls[d][1] + [(0, 0, 0x2, USERS)])   # an administrator's folder others may add to: strict too
    assert "Users" in siteconfig.read_file()["problem"] and siteconfig.value("updates") == "off"


def test_windows_no_celeris_folder_is_no_policy_whatever_the_folders_above(windows):
    f, acls = windows
    d, up = os.path.dirname(str(f)), os.path.dirname(os.path.dirname(str(f)))
    acls[up] = (ME, acls[up][1] + [(0, 0x03, FULL, AUTH)])  # a sloppy ProgramData: a user's, anybody may change it
    f.unlink()
    os.rmdir(d)
    assert siteconfig.read_file()["problem"] == ""
    assert all(siteconfig.policy(k)["value"] == v[1] for k, v in siteconfig.POLICY.items())


def test_windows_acl_rules_alone():
    q = "C:\\ProgramData\\Celeris\\celeris.yaml"
    assert siteconfig._acl_problem(q, ADMINS, [(0, 0x08, FULL, USERS)], True) == ""      # (inherit-only: not this object)
    assert siteconfig._acl_problem(q, ADMINS, [(0, 0, 0x6, USERS)], False) == ""         # (adding, further up: allowed)
    assert "Users" in siteconfig._acl_problem(q, ADMINS, [(0, 0, 0x6, USERS)], True)
    assert "GENERIC" not in siteconfig._acl_problem(q, ADMINS, [(0, 0, 0x40000000, USERS)], True) and \
        siteconfig._acl_problem(q, ADMINS, [(0, 0, 0x40000000, USERS)], True)
    assert siteconfig._acl_problem(q, ADMINS, [(0, 0, 0x10000000, USERS)], False)        # GENERIC_ALL
    assert "not to Administrators" in siteconfig._acl_problem(q, ME, [], True)


def test_windows_trust_is_checked_at_every_reading(windows):
    """An owner or access-list change leaves the stat as it was: the cached reading is not reused across it, either way."""
    f, acls = windows
    assert siteconfig.value("updates") == "off" and not siteconfig.read_file()["problem"]
    acls[str(f)][1].append((0, 0, 0x2, USERS))         # (no _CACHE.clear: the same stat)
    assert siteconfig.read_file()["problem"] and siteconfig.value("downloads") == "off"
    acls[str(f)][1].pop()                                # repaired: used again at once
    assert not siteconfig.read_file()["problem"] and siteconfig.value("downloads") == "allowed"


class _St:
    def __init__(self, attrs=0):
        self.st_file_attributes = attrs


def test_windows_path_components(windows, monkeypatch):
    f, acls = windows
    chain = []
    q = str(f)
    while True:
        chain.append(q)
        if os.path.dirname(q) == q:
            break
        q = os.path.dirname(q)
    mid = chain[len(chain) // 2]
    junction = lambda q: _St(0x400 if q == mid else 0)                           # noqa: E731
    assert "link or junction" in siteconfig._windows_problem(str(f), lstat=junction)
    assert siteconfig._windows_problem(str(f), exists=False, lstat=junction) == ""    # (above the folder: not looked at)
    at_folder = lambda q: _St(0x400 if q == os.path.dirname(str(f)) else 0)       # noqa: E731
    assert "link or junction" in siteconfig._windows_problem(str(f), exists=False, lstat=at_folder)
    at_file = lambda q: _St(0x400 if q == str(f) else 0)                          # noqa: E731
    assert "link or junction" in siteconfig._windows_problem(str(f), exists=False, lstat=at_file)

    def denied(q):
        if q == mid:
            raise PermissionError(5, "Access is denied", q)
        return _St()
    assert "cannot be looked at" in siteconfig._windows_problem(str(f), lstat=denied)
    assert siteconfig._windows_problem(str(f), exists=False, lstat=denied) == ""

    def denied_folder(q):
        if q == os.path.dirname(str(f)):
            raise PermissionError(5, "Access is denied", q)
        return _St()
    assert "cannot be looked at" in siteconfig._windows_problem(str(f), exists=False, lstat=denied_folder)

    def vanished(q):
        if q == mid:
            raise FileNotFoundError(2, "not found", q)
        return _St()
    assert "vanished" in siteconfig._windows_problem(str(f), lstat=vanished)
    assert siteconfig._windows_problem(str(f), exists=False, lstat=vanished) == ""
    assert "network share" in siteconfig._windows_problem("//server/share/Celeris/celeris.yaml")
    acls[str(f)][1].append((0, 0, 0x100, USERS))        # FILE_WRITE_ATTRIBUTES (hidden, read-only) on the file
    assert "Users" in siteconfig._windows_problem(str(f))


# ---------------------------------------------------------------------- the update path with the policy (merge with the Windows fix)
def test_the_guard_copy_reads_the_policy_beside_it(admin, tmp_path):
    """start_guard's copy runs with python -I from its own folder: it loads the siteconfig.py written beside it, so an
    `allowed` policy lets git use its transports and `off` refuses updates and turns them off."""
    import subprocess
    import sys
    script = su.guard_code(str(tmp_path / "guards"), "t1")
    off = admin("updates: off\n")
    probe = (
        "import json, os, runpy, sys\n"
        "m = runpy.run_path(sys.argv[1])\n"
        "sc = m['_siteconfig']()\n"
        "out = dict(loaded=sc.__file__ if sc else None)\n"
        "sc._TEST_PATH = os.path.join(sys.argv[2], 'none', 'celeris.yaml')\n"           # (no Celeris folder: no policy)
        "out['allowed'] = [m['update_refused'](), m['_env']().get('GIT_CONFIG_VALUE_0')]\n"
        "sc._TEST_PATH, sc.TRUSTED_UIDS = sys.argv[3], (0, os.getuid()) if hasattr(os, 'getuid') else (0,)\n"
        "sc._CACHE.clear()\n"
        "out['off'] = [m['update_refused'](), m['_env']().get('GIT_CONFIG_VALUE_0')]\n"
        "print(json.dumps(out))\n")
    r = subprocess.run([sys.executable, "-I", "-c", probe, script, str(tmp_path), str(off)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["loaded"] == os.path.join(os.path.dirname(script), "siteconfig.py")
    assert got["allowed"] == ["", None]
    assert got["off"][0] and "administrator" in got["off"][0] and got["off"][1] == "never"


def test_a_rollback_pip_runs_offline_under_the_policy(admin, monkeypatch, capsys):
    monkeypatch.setenv("PIP_INDEX_URL", "https://example.org/simple")
    monkeypatch.setenv("PIP_FIND_LINKS", "https://example.org/links")
    cmd = ["python", "-m", "pip", "install", "--no-input", "-e", "/x"]
    admin("updates: allowed\n")
    assert _rescue.offline_pip(cmd, dict(os.environ)) == (cmd, dict(os.environ), False)
    for level in ("off", "notify"):
        admin(f"updates: {level}\n")
        c, env, offline = _rescue.offline_pip(cmd, dict(os.environ))
        assert offline and c[:6] == ["python", "-m", "pip", "install", "--no-index", "--no-build-isolation"]
        assert env["PIP_NO_INDEX"] == "1" and env["PIP_CONFIG_FILE"] == os.devnull and env["UV_OFFLINE"] == "1"
        assert "PIP_INDEX_URL" not in env and "PIP_FIND_LINKS" not in env
    ran = []
    monkeypatch.setattr(su, "install", lambda: dict(root="/x", kind="checkout"))
    monkeypatch.setattr(su, "rollback", lambda inst, old, expect="": (True, ""))
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    monkeypatch.setattr(su, "_run", lambda cmd, cwd=None, timeout=None, env=None: (ran.append((cmd, env)), (1, "", "no index"))[1])
    monkeypatch.setattr(_rescue, "record", lambda *a, **k: "")
    assert su._cli_back("a" * 40, "b" * 40, "a test", pip_back=cmd) == 1
    (c, env), = ran
    assert "--no-index" in c and env["PIP_NO_INDEX"] == "1" and "PIP_INDEX_URL" not in env
    assert "without the network" in capsys.readouterr().out


@pytest.mark.parametrize("level", ["off", "notify"])
def test_cli_takes_the_update_back_when_the_policy_changes_during_the_check(admin, flow, capsys, monkeypatch, level):  # noqa: F811
    repo, done, w = flow
    admin("updates: allowed\n")
    before = repo.head()
    repo.push("celeris/other.py", "z = 2\n", "a change")
    calls = []

    def verify():
        calls.append(1)
        if len(calls) == 1:                              # (the administrator turns updates off while the new code is checked)
            admin(f"updates: {level}\n")
        return True, ""
    monkeypatch.setattr(su, "verify_code", verify)
    assert su.cli(["--yes"]) == 1
    out = capsys.readouterr().out
    assert "administrator" in out and "put back" in out and repo.head() == before
    last = _rescue.read_history(repo.clone)["entries"][-1]
    assert last["result"] == "rolled_back" and "changed while the new code was checked" in last["words"]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="the administrator's file's owner: Linux and macOS")
def test_the_check_never_writes_a_locked_project_list(tmp_path, monkeypatch):
    """A locked CELERIS_PROJECTS (or Celeris folder) names the user's or the administrator's own list: the update's check, a
    process of its own whose import of the package applies the locks, keeps its temporary ones and registers nothing there.
    (sitecustomize: the check's process reads this test's administrator's file, as an installed one would be read.)"""
    etc = tmp_path / "etc-celeris"
    etc.mkdir()
    os.chmod(etc, 0o755)
    listed = tmp_path / "users-projects.json"
    conf = tmp_path / "users-config"
    f = etc / "celeris.yaml"
    anchors = tmp_path / "anchors-of-the-admin"
    f.write_text(f"locked:\n  CELERIS_PROJECTS: {listed}\n  CELERIS_CONFIG_DIR: {conf}\n  CELERIS_AUDIT_ANCHOR_DIR: {anchors}\n")
    os.chmod(f, 0o644)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import importlib.util, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('celeris.siteconfig', {os.path.join(su.package_root(), 'celeris', 'siteconfig.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        f"m._TEST_PATH, m.TRUSTED_UIDS = {str(f)!r}, (0, os.getuid())\n"
        "sys.modules['celeris.siteconfig'] = m\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site), su.package_root()]))
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    ok, text = su.verify_code()
    assert ok, text
    assert not listed.exists() and not (conf / "projects.json").exists() and not anchors.exists()


def test_the_guards_pip_runs_with_no_network_under_the_policy(admin, monkeypatch):
    seen = []
    monkeypatch.setattr(_rescue, "run", lambda cmd, cwd=None, timeout=None, env=None: (seen.append((cmd, env)), (1, "", "x"))[1])
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:3128")
    monkeypatch.setenv("NO_PROXY", "*")
    admin("updates: off\n")
    code, text, offline = _rescue.pip_back(["pip", "install", "pkg @ https://example.org/pkg.whl"], "/x")
    (cmd, env), = seen
    assert offline and code == 1 and cmd[:4] == ["pip", "install", "--no-index", "--no-build-isolation"]
    assert env["HTTPS_PROXY"] == env["https_proxy"] == env["HTTP_PROXY"] == _rescue.DEAD_PROXY and "NO_PROXY" not in env
    assert env["GIT_CONFIG_KEY_0"] == "protocol.allow" and env["GIT_CONFIG_VALUE_0"] == "never"
    admin("updates: allowed\n")
    seen.clear()
    _rescue.pip_back(["pip", "install", "x"], "/x")
    assert seen[0][0] == ["pip", "install", "x"] and seen[0][1]["HTTPS_PROXY"] == "http://proxy.example.org:3128"


def test_cli_runs_no_pip_when_the_policy_changes_while_it_prepares(admin, flow, capsys, monkeypatch):  # noqa: F811
    repo, done, w = flow
    admin("updates: allowed\n")
    before = repo.head()
    repo.push("celeris/other.py", "z = 2\n", "a change")
    monkeypatch.setattr(su, "needs_changed", lambda inst, a, b: dict(deps=["x"]))
    monkeypatch.setattr(su, "reinstall_command", lambda inst, changed: ["pip-new", "install", "x"])
    monkeypatch.setattr(su, "restore_command", lambda inst, old: (admin("updates: off\n"), ["pip-old", "install", "-e", "."])[1])
    real, ran = su._run, []
    monkeypatch.setattr(su, "_run", lambda cmd, **kw: (ran.append(cmd), real(cmd, **kw))[1] if cmd[0] == "git"
                        else (ran.append(cmd), (0, "", ""))[1])
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    assert su.cli(["--yes"]) == 1
    assert not [c for c in ran if c[0].startswith("pip")] and repo.head() == before
    assert "administrator" in capsys.readouterr().out
