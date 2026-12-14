# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Release installs in selfupdate: a copy under <prefix>/app with <prefix>/install.json (source "release") learns from the
GitHub releases API that a newer release is out; no git, no button. No network: the API call is replaced.

    CELERIS_DEVICE=cpu pytest -q tests/test_selfupdate_release.py
"""
import json
import os

import pytest

from celeris import selfupdate as su

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    app = tmp_path / "prefix" / "app"
    app.mkdir(parents=True)
    (app / "pyproject.toml").write_text('[project]\nname = "celeris"\nversion = "0.4.0"\n', encoding="utf-8")
    (tmp_path / "prefix" / "install.json").write_text(json.dumps(dict(source="release", version="0.4.0", complete=True)), encoding="utf-8")
    return tmp_path / "prefix"


def release(monkeypatch, status, body=None):
    monkeypatch.setattr(su, "_latest_release", lambda: (status, body or {}))


def test_release_install_detected(prefix):
    i = su.install(str(prefix / "app"))
    assert i["kind"] == "copy" and i["how"] == "release" and i["release_version"] == "0.4.0"


def test_by_hand_release_text(prefix):
    assert su.by_hand(su.install(str(prefix / "app"))) == (
        "To update: download the newest release from https://github.com/dzyla/celeris/releases, unpack it and run install "
        "(install.bat on Windows, install.command on a Mac, install.sh on Linux).")
    assert su.refusals(su.install(str(prefix / "app"))) == [su.by_hand(su.install(str(prefix / "app")))]


def test_plain_copy_and_other_sources_unchanged(prefix):
    (prefix / "install.json").write_text(json.dumps(dict(source="git", version="0.4.0")), encoding="utf-8")
    i = su.install(str(prefix / "app"))
    assert i["kind"] == "copy" and i["how"] == "" and "without git history" in su.by_hand(i)
    (prefix / "install.json").write_text("not json", encoding="utf-8")
    assert su.install(str(prefix / "app"))["how"] == ""
    os.remove(prefix / "install.json")
    assert su.install(str(prefix / "app"))["how"] == "" and su.check(su.install(str(prefix / "app")))["state"] == "no_git"


def test_newer_release_available(prefix, monkeypatch):
    release(monkeypatch, 200, dict(tag_name="v0.5.0", html_url="https://github.com/dzyla/celeris/releases/tag/v0.5.0"))
    r = su.check(su.install(str(prefix / "app")))
    assert (r["state"], r["tag"], r["version"], r["link"]) == ("release_available", "v0.5.0", "0.5.0",
                                                               "https://github.com/dzyla/celeris/releases/tag/v0.5.0")


def test_equal_or_older_release_is_up_to_date(prefix, monkeypatch):
    for tag in ("v0.4.0", "0.3.9", "v0.4"):
        release(monkeypatch, 200, dict(tag_name=tag, html_url="x"))
        assert su.check(su.install(str(prefix / "app")))["state"] == "up_to_date"
    release(monkeypatch, 200, dict(tag_name="v0.10.0", html_url="x"))        # (numbers, not text)
    assert su.check(su.install(str(prefix / "app")))["state"] == "release_available"


@pytest.mark.parametrize("status", [401, 403, 404])
def test_private_repo_404_is_silent(prefix, monkeypatch, status):
    release(monkeypatch, status)
    inst = su.install(str(prefix / "app"))
    r = su.check(inst)
    assert r["state"] == "no_access"


@pytest.mark.parametrize("status", [0, 500])
def test_network_trouble_is_offline(prefix, monkeypatch, status):
    release(monkeypatch, status)
    assert su.check(su.install(str(prefix / "app")))["state"] == "offline"


def test_garbage_answer_never_raises(prefix, monkeypatch):
    release(monkeypatch, 200, dict(tag_name=None))
    assert su.check(su.install(str(prefix / "app")))["state"] == "offline"


def test_latest_release_asks_anonymously(monkeypatch):
    seen = {}

    class Resp:
        status = 200
        def read(self): return b'{"tag_name": "v1.0.0"}'
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake(req, timeout=None):
        seen.update(url=req.full_url, headers={k.lower(): v for k, v in req.header_items()}, timeout=timeout)
        return Resp()

    monkeypatch.setattr(su.urllib.request, "urlopen", fake)
    assert su._latest_release() == (200, {"tag_name": "v1.0.0"})
    assert seen["url"] == "https://api.github.com/repos/dzyla/celeris/releases/latest" and seen["timeout"] == 5
    assert seen["headers"]["user-agent"] == "celeris" and seen["headers"]["accept"] == "application/vnd.github+json"
    assert "authorization" not in seen["headers"]


def test_latest_release_errors(monkeypatch):
    import urllib.error

    def http(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)

    def down(req, timeout=None):
        raise OSError("no route")

    monkeypatch.setattr(su.urllib.request, "urlopen", http)
    assert su._latest_release()[0] == 404
    monkeypatch.setattr(su.urllib.request, "urlopen", down)
    assert su._latest_release() == (0, {})


def test_header_item(prefix, monkeypatch):
    u = su.Updates.__new__(su.Updates)
    u.paused, u.auto = "", {}
    r = dict(state="release_available", tag="v0.5.0", version="0.5.0", link="https://x/y", remote_commit="")
    assert u._notice(r, False) == dict(kind="release", key="v0.5.0", tag="v0.5.0", version="0.5.0", link="https://x/y")
    assert u._notice(dict(state="no_access", remote_commit=""), False) is None
    assert u._notice(dict(state="up_to_date", remote_commit=""), False) is None


def test_container_checks_releases_without_automatic_application(tmp_path, monkeypatch):
    root = tmp_path / "site-packages"
    root.mkdir()
    monkeypatch.setattr(su, "package_root", lambda: str(root))
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    monkeypatch.setenv(su.IMAGE_ENV, "-cu126")
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "on")
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "on")
    release(monkeypatch, 200, dict(tag_name="v0.5.0"))

    updates = su.Updates(str(tmp_path), served=True)
    assert updates.check_now()["state"] == "release_available"
    assert updates.auto_tick() == "off"
    payload = updates.payload()
    assert payload["check"]["on"] and payload["notice"]["kind"] == "release"
    assert not payload["auto"]["on"] and not payload["auto"]["settable"]
    assert "pull ghcr.io/dzyla/celeris:0.5.0-cu126" in payload["by_hand"]


def test_checkout_install_unchanged(tmp_path):
    import subprocess
    root = tmp_path / "co"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (tmp_path / "install.json").write_text(json.dumps(dict(source="release", version="0.4.0")), encoding="utf-8")
    i = su.install(str(root))
    assert i["kind"] == "checkout" and i["how"] in ("editable", "pythonpath")


def test_dashboard_header_handles_release():
    js = open(os.path.join(REPO, "celeris", "web", "update.js"), encoding="utf-8").read()
    assert "n.kind === 'release'" in js
    assert "is available" in js and "Download" in js and "unpack it and run install" in js
    assert "'Update and restart'" in js and "n.kind !== 'release'" in js           # (no button for a release)


def test_release_download_link_only_github():
    """The Download link of a release notice is the server's link only when it is a GitHub page."""
    import shutil
    import subprocess
    js = open(os.path.join(REPO, "celeris", "web", "update.js"), encoding="utf-8").read()
    assert "E(releaseLink(n))" in js and "E(n.link)" not in js
    lines = [ln for ln in js.splitlines() if "const RELEASES =" in ln or "const releaseLink =" in ln]
    assert len(lines) == 2
    node = shutil.which("node")
    if node is None:
        return
    cases = ["https://github.com/dzyla/celeris/releases/tag/v1.0", "javascript:alert(1)", "https://evil.example/x",
             "https://github.com.evil.example/x", None]
    code = "\n".join(lines) + "\nfor (const l of %s) console.log(releaseLink({link: l}));" % json.dumps(cases)
    out = subprocess.run([node, "-e", code], capture_output=True, text=True, timeout=60, encoding="utf-8").stdout.split()
    assert out == [cases[0]] + ["https://github.com/dzyla/celeris/releases"] * 4


# ---- celeris update for installs without git: it asks GitHub and says how to update by hand ----

def _cli(monkeypatch, root, argv, dist=("", {})):
    monkeypatch.setattr(su, "package_root", lambda: str(root))
    monkeypatch.setattr(su, "_dist", lambda: dist)
    return su.cli(argv)


def test_cli_check_on_a_release_install_asks_github(prefix, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(su, "_latest_release", lambda: (asked.append(1), (200, dict(
        tag_name="v0.4.1", html_url="https://github.com/dzyla/celeris/releases/tag/v0.4.1")))[1])
    assert _cli(monkeypatch, prefix / "app", ["--check"]) == 0 and asked
    out = capsys.readouterr().out
    assert "Celeris 0.4.1 is available (https://github.com/dzyla/celeris/releases/tag/v0.4.1)" in out
    assert "this install has 0.4.0" in out and "unpack it and run install" in out
    assert _cli(monkeypatch, prefix / "app", []) == 1            # updated by hand: never "updated"


def test_cli_check_release_up_to_date_and_offline(prefix, monkeypatch, capsys):
    release(monkeypatch, 200, dict(tag_name="v0.4.0", html_url="x"))
    assert _cli(monkeypatch, prefix / "app", ["--check"]) == 0
    assert "Up to date" in capsys.readouterr().out
    release(monkeypatch, 0)
    assert _cli(monkeypatch, prefix / "app", ["--check"]) == 2
    assert "Cannot ask GitHub" in capsys.readouterr().out


def _site(tmp_path):
    sp = tmp_path / "env" / "lib" / "python3.12" / "site-packages"
    (sp / "celeris").mkdir(parents=True)
    return sp


def test_wheel_install_checks_releases_and_names_the_wheel(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.delenv(su.IMAGE_ENV, raising=False)
    sp = _site(tmp_path)
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    inst = su.install(str(sp))
    assert inst["kind"] == "wheel" and not inst.get("container")
    release(monkeypatch, 200, dict(tag_name="v0.4.1", html_url="https://github.com/dzyla/celeris/releases/tag/v0.4.1"))
    r = su.check(inst)
    assert r["state"] == "release_available" and r["version"] == "0.4.1"
    text = su.by_hand(inst, r)
    assert "celeris-0.4.1-py3-none-any.whl" in text and "releases/tag/v0.4.1" in text and "git+" not in text
    assert "git+" not in su.by_hand(inst)
    assert _cli(monkeypatch, sp, ["--check"], dist=("0.4.0", {})) == 0
    assert "celeris-0.4.1-py3-none-any.whl" in capsys.readouterr().out


def test_wheel_from_git_keeps_the_git_instruction(tmp_path, monkeypatch):
    monkeypatch.delenv(su.IMAGE_ENV, raising=False)
    sp = _site(tmp_path)
    url = {"url": "https://github.com/dzyla/celeris.git", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", url))
    assert 'pip install --upgrade "git+https://github.com/dzyla/celeris.git"' in su.by_hand(su.install(str(sp)))


@pytest.mark.parametrize("change", ["version", "source"])
def test_wheel_check_cache_tracks_the_installed_version_and_source(tmp_path, monkeypatch, change):
    sp = _site(tmp_path)
    monkeypatch.setattr(su, "package_root", lambda: str(sp))
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "on")
    release(monkeypatch, 200, dict(tag_name="v0.4.1"))
    assert su.Updates(str(tmp_path)).check_now()["state"] == "release_available"

    if change == "version":
        monkeypatch.setattr(su, "_dist", lambda: ("0.4.1", {}))
        expected = "up_to_date"
    else:
        vcs = dict(url="https://example.org/celeris.git", vcs_info=dict(commit_id="a" * 40))
        monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", vcs))
        monkeypatch.setattr(su, "_remote_commit", lambda *a: ("b" * 40, None))
        expected = "differs"

    assert su.Updates(str(tmp_path)).check_now(min_age=60)["state"] == expected


@pytest.mark.parametrize("suffix", ["", "-cu126"])
def test_container_image_names_the_newer_image_tag(tmp_path, monkeypatch, suffix):
    monkeypatch.setenv(su.IMAGE_ENV, suffix)
    sp = _site(tmp_path)
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    inst = su.install(str(sp))
    assert inst["container"] == f"ghcr.io/dzyla/celeris:<version>{suffix}"
    release(monkeypatch, 200, dict(tag_name="v0.4.1", html_url="https://github.com/dzyla/celeris/releases/tag/v0.4.1"))
    text = su.by_hand(inst, su.check(inst))
    assert f"pull ghcr.io/dzyla/celeris:0.4.1{suffix} " in text and "pip install" not in text.split("A pip")[0]


def test_dockerfiles_say_which_image_they_are():
    for path, suffix in (("Dockerfile", ""), (os.path.join("container", "Dockerfile.cu126"), "-cu126")):
        text = open(os.path.join(REPO, path), encoding="utf-8").read()
        assert f"\nARG IMAGE_SUFFIX={suffix}\n" in text and f"ENV {su.IMAGE_ENV}=${{IMAGE_SUFFIX}}" in text


def test_checkout_version_is_read_from_pyproject(tmp_path, monkeypatch):
    """A pull that changed only the version (no pip run): the checkout's pyproject.toml, not the editable install's
    metadata, says which version runs."""
    import subprocess
    root = tmp_path / "co"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "pyproject.toml").write_text('[project]\nname = "celeris"\nversion = "0.4.1"\n', encoding="utf-8")
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    inst = su.install(str(root))
    assert inst["kind"] == "checkout" and inst["version"] == "0.4.1"
    assert su.describe_version(inst)["package"] == "0.4.1"
    os.remove(root / "pyproject.toml")
    assert su.install(str(root))["version"] == "0.4.0"           # no pyproject.toml: the metadata's


def test_a_release_candidate_wheel_sees_the_final_release(tmp_path, monkeypatch):
    monkeypatch.delenv(su.IMAGE_ENV, raising=False)
    sp = _site(tmp_path)
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.1rc1", {}))
    release(monkeypatch, 200, dict(tag_name="v0.4.1", html_url="https://github.com/dzyla/celeris/releases/tag/v0.4.1"))
    assert su.check(su.install(str(sp)))["state"] == "release_available"


def test_dialog_words_follow_the_update_source(tmp_path, monkeypatch):
    """An up-to-date container or wheel is told by GitHub's releases, not 'Up to date with origin/'."""
    monkeypatch.setenv(su.IMAGE_ENV, "")
    sp = _site(tmp_path)
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))
    assert su.from_releases(su.install(str(sp)))
    url = {"url": "https://github.com/dzyla/celeris.git", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", url))
    assert not su.from_releases(su.install(str(sp)))
    js = open(os.path.join(REPO, "celeris", "web", "update.js"), encoding="utf-8").read()
    assert "const byRelease = !!u.install.releases;" in js and "no newer release on GitHub" in js


def test_workflow_tags_each_image_with_the_suffix_it_names():
    """The release workflow pushes each Dockerfile's image as <version><suffix>: that suffix is the image's own
    CELERIS_IMAGE_SUFFIX (what celeris update tells a container user to pull)."""
    import re
    import yaml
    wf = yaml.safe_load(open(os.path.join(REPO, ".github", "workflows", "release.yml"), encoding="utf-8"))
    pairs = wf["jobs"]["image"]["strategy"]["matrix"]["include"]
    assert len(pairs) == 2
    for p in pairs:
        text = open(os.path.join(REPO, p["dockerfile"]), encoding="utf-8").read()
        m = re.search(r"^ARG IMAGE_SUFFIX=(.*)$", text, re.M)
        assert m and m.group(1).strip() == p["suffix"], p["dockerfile"]
    steps = " ".join(s.get("run", "") for s in wf["jobs"]["image"]["steps"])
    assert '"$img:$VERSION$SUFFIX"' in steps and "CELERIS_IMAGE_SUFFIX'] == os.environ['WANT']" in steps
