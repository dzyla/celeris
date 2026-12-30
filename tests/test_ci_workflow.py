# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The CI workflows read as data: no job on the self-hosted runner runs code of a pull request from a fork (the runner
keeps state between jobs), concurrency never cancels a run on main or the scheduled one, and the released workflow
(tests.yml) names no self-hosted runner while the development repository's self-hosted workflow is left out of a
release (.gitattributes export-ignore) and installs as tests.yml does."""
import glob
import os
import re
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")
WORKFLOW = os.path.join(WORKFLOWS, "tests.yml")
SELF_HOSTED = os.path.join(WORKFLOWS, "tests-self-hosted.yml")
SANDBOX = "./.github/actions/job-sandbox"
PUBLIC_ONLY = ("!startsWith(github.ref, 'refs/tags/') && "           # (a tag's commit was tested by its push to main)
               "(github.event.repository.visibility == 'public' || "    # (a schedule event has no repository object:
               "github.repository == 'dzyla/celeris')")                # the public repository by name too)
RELEASE = os.path.join(WORKFLOWS, "release.yml")
GUARD = ("github.event_name != 'pull_request' || "
         "github.event.pull_request.head.repo.full_name == github.repository")


def _workflow(path=WORKFLOW):
    with open(path, encoding="utf-8") as f:
        w = yaml.safe_load(f)
    w["on"] = w.pop(True, w.get("on"))              # (YAML 1.1 reads the key `on` as True)
    return w


def _flat(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _self_hosted(job) -> bool:
    runs = job.get("runs-on")
    vals = runs if isinstance(runs, list) else [runs]
    if any("self-hosted" in str(v) for v in vals):
        return True
    if any("${{" in str(v) for v in vals):          # (an expression: every value its matrix can give)
        for v in (job.get("strategy") or {}).get("matrix", {}).values():
            if any("self-hosted" in str(x) for x in (v if isinstance(v, list) else [v])):
                return True
    return False


def _guarded(cond) -> bool:
    c = _flat(cond)
    return c == GUARD or c.startswith(f"({GUARD}) &&")


def _test_workflows() -> list:
    """tests.yml and, in the development repository, tests-self-hosted.yml (a release tree has no such file)."""
    return [p for p in (WORKFLOW, SELF_HOSTED) if os.path.exists(p)]


def test_no_pull_request_target():
    """pull_request_target runs with the base repository's token and secrets on a fork's code: never."""
    for p in sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml"))):
        assert "pull_request_target" not in _workflow(p)["on"], p


def test_every_self_hosted_job_refuses_fork_pull_requests():
    found = []
    for p in sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml"))):
        jobs = _workflow(p)["jobs"]
        hosted = [n for n, j in jobs.items() if _self_hosted(j)]
        found += hosted
        bad = [n for n in hosted if not _guarded(jobs[n].get("if"))]
        assert not bad, f"{os.path.basename(p)}: self-hosted jobs without the same-repository guard: {bad}"
    if os.path.exists(SELF_HOSTED):
        assert found, "no self-hosted job found: the check would pass vacuously"


def _steps_use(job, action) -> bool:
    return any(isinstance(s, dict) and s.get("uses") == action for s in job.get("steps") or [])


def test_released_workflow_names_no_self_hosted_runner():
    """A public repository cannot use the development runner: a job waiting for it would never end. tests.yml (it
    ships) runs on GitHub-hosted runners only, needs no sandbox action, and its Linux jobs run only where the event
    says the repository is public or it is the public repository by name - a scheduled run carries no repository
    object (a private copy runs the lists on its own runner)."""
    jobs = _workflow()["jobs"]
    assert not [n for n, j in jobs.items() if _self_hosted(j)]
    assert not [n for n, j in jobs.items() if _steps_use(j, SANDBOX)]
    linux = [n for n, j in jobs.items() if j.get("runs-on") == "ubuntu-latest" and n != "tag-commit-tested"]
    assert linux and all(_flat(jobs[n].get("if")) == PUBLIC_ONLY for n in linux), linux
    # (a tag skips them: one job then checks that the push of its commit to main ran them)
    assert _flat(jobs["tag-commit-tested"]["if"]) == PUBLIC_ONLY.replace("!startsWith(github.ref, 'refs/tags/')",
                                                                         "startsWith(github.ref, 'refs/tags/v')")


def test_self_hosted_workflow_and_its_action_stay_out_of_a_release():
    """Every workflow file naming the self-hosted runner, and the sandbox action, are export-ignored."""
    with open(os.path.join(ROOT, ".gitattributes"), encoding="utf-8") as f:
        ignored = {ln.split()[0].rstrip("/") for ln in f
                   if ln.strip() and not ln.startswith("#") and "export-ignore" in ln.split()[1:]}
    for p in sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml"))):
        if any(_self_hosted(j) for j in _workflow(p)["jobs"].values()):
            assert os.path.relpath(p, ROOT).replace(os.sep, "/") in ignored, p
    assert SANDBOX[2:] in ignored


def test_self_hosted_jobs_run_what_the_released_ones_run():
    """The self-hosted copies of tests.yml's jobs run the same lists and install as tests.yml does: the installer
    steps are the same after the sandbox step. A self-hosted job without a counterpart runs local lists only
    (tests/ci_*_local.txt: tests GitHub's hosted runners cannot run reliably, tests/test_ci_coverage.py), with the
    install steps of its hosted list's job."""
    if not os.path.exists(SELF_HOSTED):
        return
    rel, dev = _workflow()["jobs"], _workflow(SELF_HOSTED)["jobs"]
    runs = lambda j: [s.get("run") for s in j["steps"] if isinstance(s, dict) and "pytest" in str(s.get("run"))]
    for name, job in dev.items():
        if name not in rel:
            lists = re.findall(r"tests/(ci_\w+\.txt)", " ".join(runs(job)))
            assert lists and all(x.endswith("_local.txt") for x in lists), \
                f"tests-self-hosted.yml job {name} has no counterpart in tests.yml and runs lists other than local ones"
            hosted = name[:-len("-local")] if name.endswith("-local") else None
            assert hosted in dev, f"tests-self-hosted.yml job {name}: a local job is named <job>-local after its hosted job"
            # (the same steps - installs and the pytest command - as its hosted job, the list's name aside)
            hosted_list = lambda s: dict(s, run=s["run"].replace("_local.txt", ".txt")) if isinstance(s, dict) and "run" in s else s
            assert [hosted_list(s) for s in job["steps"]] == dev[hosted]["steps"], f"{name}: the steps of {hosted}, its list aside"
            for key in ("env", "if", "strategy", "defaults", "runs-on"):            # (the shards come from the matrix)
                assert job.get(key) == dev[hosted].get(key), f"{name}: {key} as in {hosted}"
            continue
        if name != "installer-linux":
            assert runs(job) == runs(rel[name]), name
    steps = [s for s in dev["installer-linux"]["steps"] if s.get("uses") != SANDBOX]
    assert steps == rel["installer-linux"]["steps"] == rel["installer"]["steps"]


def test_guard_check_catches_a_job_without_it():
    """The check itself: a self-hosted job with no `if`, with another `if`, or with the guard ORed away fails it."""
    assert not _guarded(None) and not _guarded("github.event_name == 'push'")
    assert not _guarded(f"({GUARD}) || true") and _guarded(f"({GUARD}) && inputs.x")
    assert _self_hosted({"runs-on": ["self-hosted", "linux"]}) and _self_hosted({"runs-on": "self-hosted"})
    assert _self_hosted({"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"os": ["self-hosted"]}}})
    assert not _self_hosted({"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"os": ["windows-latest"]}}})


def test_concurrency_cancels_only_pull_requests():
    """One group per event and ref (a push to main never shares one with the weekly schedule or a dispatch),
    and only a pull request's newer push cancels a run in progress: runs on main finish."""
    groups_of = {p: _flat(_workflow(p)["concurrency"]["group"]) for p in _test_workflows()}
    assert len(set(groups_of.values())) == len(groups_of), ("concurrency groups are shared by every workflow of a "
                                                            f"repository: one name per file {groups_of}")
    for p in _test_workflows():
        _check_concurrency(_workflow(p)["concurrency"])


def _check_concurrency(c):
    group = _flat(c["group"])
    assert "github.event_name" in group and "github.ref" in group, group
    assert _flat(c["cancel-in-progress"]) == "${{ github.event_name == 'pull_request' }}"
    # what the expressions give per event (GitHub's github.ref for each): distinct groups, cancel for PRs only
    ev = {"push": "refs/heads/main", "schedule": "refs/heads/main", "workflow_dispatch": "refs/heads/main",
          "pull_request": "refs/pull/7/merge"}
    groups = {e: group.replace("${{ github.event_name }}", e).replace("${{ github.ref }}", r) for e, r in ev.items()}
    assert "${{" not in "".join(groups.values()) and len(set(groups.values())) == len(ev), groups


def test_latest_is_the_version_tags_image():
    """:latest is the attested version tag's manifest itself (same digest), not a new index around it: provenance and
    SBOM attestations name that digest, so a client verifying :latest would reject a wrapped one."""
    if not os.path.exists(RELEASE):
        return
    run = "\n".join(s.get("run") or "" for s in _workflow(RELEASE)["jobs"]["latest"]["steps"] if isinstance(s, dict))
    assert "imagetools create" in run and "--prefer-index=false" in run, run
    assert "--raw" in run and "sha256sum" in run, "the step compares the digests of :latest and the version tag"


@pytest.mark.skipif(sys.platform != "linux", reason="the release step runs on Linux")
def test_latest_verification_fails_when_registry_manifest_lookups_fail():
    if not os.path.exists(RELEASE):
        return
    step = next(s for s in _workflow(RELEASE)["jobs"]["latest"]["steps"] if s.get("name") == "Tag latest")
    docker = 'docker() { if [ "$3" = inspect ]; then echo "registry unavailable" >&2; return 1; fi; }\n'
    result = subprocess.run(["bash", "-e", "-c", docker + step["run"]], capture_output=True, text=True,
                            env={**os.environ, "VERSION": "1.2.3", "GITHUB_REPOSITORY_OWNER": "Celeris"})
    assert "registry unavailable" in result.stderr
    assert result.returncode != 0
