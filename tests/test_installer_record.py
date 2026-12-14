# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Installer record layer: install folder, install.json, clean environment for uv (CPU, no network)."""
import dataclasses
import os

from celeris import installer
from celeris.install_build import Build
from celeris.install_survey import System


def _system(os_name):
    return System(os=os_name, os_label=os_name, machine="x86_64", wsl=False, cluster=None, cpu="cpu", cores=4,
                  memory_gb=32.0, wsl_memory_gb=None, gpus=[])


def test_default_prefixes():
    env = {"LOCALAPPDATA": r"C:\Users\Jose Muller\AppData\Local", "HOME": "/home/u", "USERPROFILE": r"C:\Users\u"}
    assert installer.default_prefix(_system("windows"), env) == r"C:\Users\Jose Muller\AppData\Local\Celeris"
    assert installer.default_prefix(_system("windows"), {"USERPROFILE": r"C:\Users\u"}) == \
        r"C:\Users\u\AppData\Local\Celeris"
    assert installer.default_prefix(_system("macos"), env) == "/home/u/Library/Application Support/Celeris"
    assert installer.default_prefix(_system("linux"), env) == "/home/u/.local/share/celeris"
    assert installer.default_prefix(_system("linux"), {**env, "XDG_DATA_HOME": "/data/xdg"}) == "/data/xdg/celeris"


def test_target_states(tmp_path):
    assert installer.target_state(str(tmp_path / "missing")) == "empty"
    d = tmp_path / "a"
    d.mkdir()
    assert installer.target_state(str(d)) == "empty"
    (d / ".DS_Store").write_bytes(b"")
    (d / "Thumbs.db").write_bytes(b"")
    assert installer.target_state(str(d)) == "empty"
    (d / "install.json").write_text("{}", encoding="utf-8")
    assert installer.target_state(str(d)) == "celeris"
    e = tmp_path / "b"
    e.mkdir()
    (e / "notes.txt").write_text("x", encoding="utf-8")
    assert installer.target_state(str(e)) == "other"
    f = tmp_path / "c"
    f.mkdir()
    (f / ".DS_Store").write_bytes(b"not empty")
    (f / "DESKTOP.INI").write_bytes(b"[x]")
    assert installer.target_state(str(f)) == "empty"
    (f / "Thumbs.db").mkdir()                                   # a directory with a junk name is something else
    assert installer.target_state(str(f)) == "other"
    g = tmp_path / "file"
    g.write_text("x", encoding="utf-8")
    assert installer.target_state(str(g)) == "other"
    h = tmp_path / "log"                                        # an install that stopped before it began: only its log
    h.mkdir()
    (h / "install.log").write_text("=== Celeris installer ===\n", encoding="utf-8")
    assert installer.target_state(str(h)) == "empty"


def test_record_roundtrip_and_atomic(tmp_path, monkeypatch):
    prefix = str(tmp_path / "Celeris Ünï")
    assert installer.read_record(prefix) is None
    build = Build(kind="cpu", index="cpu", ok=True, reason="no GPU")
    rec = {"version": "0.3.0", "release_tag": "v0.3.0", "source": "release", "build": dataclasses.asdict(build),
           "gpus": [], "prefix": prefix, "created": "t", "updated": "t", "complete": False,
           "made": [{"type": "path", "where": "/x"}], "licence_terms": "1"}
    installer.write_record(prefix, rec)
    assert installer.read_record(prefix) == rec
    if os.name == "posix":
        um = os.umask(0)
        os.umask(um)
        assert os.stat(os.path.join(prefix, "install.json")).st_mode & 0o777 == 0o644 & ~um
    assert sorted(os.listdir(prefix)) == ["install.json"]       # no temp file left

    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(os, "replace", boom)
    try:
        installer.write_record(prefix, {**rec, "complete": True})
    except OSError:
        pass
    monkeypatch.undo()
    assert installer.read_record(prefix)["complete"] is False   # the old record is intact
    assert sorted(os.listdir(prefix)) == ["install.json"]
    with open(os.path.join(prefix, "install.json"), "w", encoding="utf-8") as f:
        f.write("{broken")
    assert installer.read_record(prefix) is None                # a damaged file reads as no record


def test_clean_env_drops_conda_and_pythonpath(tmp_path):
    env = {"PATH": "/bin", "HOME": "/h", "PYTHONPATH": "/x", "PYTHONHOME": "/y", "VIRTUAL_ENV": "/v",
           "CONDA_PREFIX": "/c", "CONDA_DEFAULT_ENV": "base", "PIP_INDEX_URL": "u", "PIP_REQUIRE_VIRTUALENV": "1",
           "UV_PYTHON": "/p", "UV_PYTHON_PREFERENCE": "only-system", "UV_PROJECT_ENVIRONMENT": "e",
           "UV_INDEX_URL": "u", "UV_NATIVE_TLS": "1", "UV_SYSTEM_CERTS": "1", "UV_HTTP_TIMEOUT": "60", "UV_CACHE_DIR": "/mine",
           "HTTPS_PROXY": "p:1", "SSL_CERT_FILE": "/c.pem"}
    out = installer.clean_env(env, str(tmp_path))
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PIP_INDEX_URL",
              "PIP_REQUIRE_VIRTUALENV",
              "UV_PYTHON", "UV_PYTHON_PREFERENCE", "UV_PROJECT_ENVIRONMENT", "UV_INDEX_URL"):
        assert k not in out
    assert out["UV_NATIVE_TLS"] == "1" and out["UV_HTTP_TIMEOUT"] == "60"
    assert out["UV_SYSTEM_CERTS"] == "1"                        # uv's current name of UV_NATIVE_TLS
    assert out["HTTPS_PROXY"] == "p:1" and out["SSL_CERT_FILE"] == "/c.pem"
    assert out["PATH"] == "/bin" and out["HOME"] == "/h"
    assert out["UV_PYTHON_INSTALL_DIR"] == os.path.join(str(tmp_path), "python")
    assert out["UV_CACHE_DIR"] == os.path.join(str(tmp_path), "cache")
    assert "PYTHONPATH" in env                                  # the input is not modified


def test_release_version_from_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "celeris"\nversion = "1.2.3"\n', encoding="utf-8")
    assert installer.release_version(str(tmp_path)) == "1.2.3"


def test_cuda_rule_keeps_an_older_records_allowlist(tmp_path, monkeypatch):
    """A record written before "unsupported_cuda_uuids" existed has only the supported list: after a code-only update
    a card outside it (a GTX 1080 beside an RTX 5090) is still skipped. A new record's explicit empty denylist skips
    nothing, and a denylist wins over the allowlist."""
    import sys
    from celeris import installer
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "env"))
    installer.write_record(str(tmp_path), {"complete": True, "supported_cuda_uuids": ["GPU-new"]})
    rule = installer.cuda_blocked_rule()
    assert rule is not None and rule(["GPU-old"]) and rule(["old"]) and not rule(["new"]) and not rule(["GPU-new"])
    assert rule([None, "GPU-new"]) is False and rule(["MIG-x", "GPU-new"]) is False and rule([None])
    installer.write_record(str(tmp_path), {"complete": True, "supported_cuda_uuids": ["GPU-new"],
                                           "unsupported_cuda_uuids": []})
    assert installer.cuda_blocked_rule() is None
    installer.write_record(str(tmp_path), {"complete": True, "supported_cuda_uuids": ["GPU-new"],
                                           "unsupported_cuda_uuids": ["GPU-old"]})
    rule = installer.cuda_blocked_rule()
    assert rule(["GPU-old"]) and rule(["MIG-slice", "GPU-old"]) and not rule(["GPU-third"])
    installer.write_record(str(tmp_path), {"complete": False, "supported_cuda_uuids": ["GPU-new"]})
    assert installer.cuda_blocked_rule() is None
