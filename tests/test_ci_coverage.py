# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every tests/test_*.py file is either run by a CI job or listed in tests/ci_excluded.txt with the reason it is not
(gpu / slow / needs data / browser ...), so a new test file cannot silently stay out of CI. The jobs of every
.github/workflows/*.yml file count; their lists are tests/ci_*.txt (read by `pytest -q $(sed 's/#.*//' tests/ci_x.txt)`),
and the released workflow, tests.yml, runs every list, so a release tree (which has no self-hosted workflow) runs them
all too. Per file only: a file a list names by node ids (file.py::test) counts as run, though a test added to it later
runs in CI only when its node id is added too."""
import glob
import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")
SHIPPED = os.path.join(WORKFLOWS, "tests.yml")
EXCLUDED = os.path.join(ROOT, "tests", "ci_excluded.txt")
LIST_REF = re.compile(r"tests/(ci_\w+\.txt)")


def _runs(path) -> list:
    """The run steps of every job of one workflow file."""
    with open(path, encoding="utf-8") as f:
        w = yaml.safe_load(f)
    return [step["run"] for job in w["jobs"].values() for step in job.get("steps") or []
            if isinstance(step, dict) and step.get("run")]


def _names(text) -> set:
    """Test files named in pytest arguments (a file::test node id counts as its file; --deselect arguments do not)."""
    text = re.sub(r"--deselect[ =]\S+", " ", text)
    return set(re.findall(r"tests/(test_\w+\.py)", text))


def _list_text(name) -> str:
    with open(os.path.join(ROOT, "tests", name), encoding="utf-8") as f:
        return "\n".join(line.split("#", 1)[0] for line in f)


def _lists_used(paths) -> set:
    return {m for p in paths for run in _runs(p) for m in LIST_REF.findall(run)}


def _in_workflow(paths=None) -> set:
    """Test files run by the jobs of these workflow files (default: all of them), inline or through a tests/ci_*.txt
    list."""
    paths = paths or sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml")))
    names = set()
    for p in paths:
        for run in _runs(p):
            names |= _names(run)
            for lst in LIST_REF.findall(run):
                names |= _names(_list_text(lst))
    return names


def _excluded() -> dict:
    """{file: reason} from tests/ci_excluded.txt: `test_x.py  reason`, # comments and blank lines ignored."""
    out = {}
    with open(EXCLUDED, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            name, reason = (line.split(None, 1) + [""])[:2]
            assert reason.strip(), f"ci_excluded.txt: {name} has no reason"
            assert name not in out, f"ci_excluded.txt: {name} listed twice"
            out[name] = reason.strip()
    return out


def _test_files() -> set:
    return {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "tests", "test_*.py"))}


def test_every_test_file_is_in_ci_or_excluded():
    listed, excluded = _in_workflow(), _excluded()
    missing = sorted(_test_files() - listed - set(excluded))
    assert not missing, ("test files in no CI list and not in tests/ci_excluded.txt (add each to a tests/ci_*.txt list, "
                         f"or exclude it with a reason): {missing}")


def test_exclusions_are_current():
    """An excluded file exists and is not also run by CI (a stale or contradictory line)."""
    listed, excluded, files = _in_workflow(), _excluded(), _test_files()
    gone = sorted(set(excluded) - files)
    both = sorted(set(excluded) & listed)
    assert not gone, f"ci_excluded.txt lists files that do not exist: {gone}"
    assert not both, f"ci_excluded.txt lists files that a CI job runs: {both}"


def test_workflow_names_only_existing_files():
    gone = sorted(_in_workflow() - _test_files())
    assert not gone, f"the CI lists name test files that do not exist: {gone}"


def test_lists_exist_and_the_released_workflow_runs_every_one():
    """Every tests/ci_*.txt list a workflow names exists, and tests.yml (the workflow a release ships) runs each list,
    so a release tree's CI covers the same files as the development repository's."""
    used = _lists_used(sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml"))))
    lists = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "tests", "ci_*.txt"))} - {"ci_excluded.txt"}
    assert used and not used - lists, f"workflows name lists that do not exist: {sorted(used - lists)}"
    assert not lists - _lists_used([SHIPPED]), f"lists tests.yml does not run: {sorted(lists - _lists_used([SHIPPED]))}"
    assert _in_workflow([SHIPPED]) == _in_workflow()


def test_list_lines_are_pytest_arguments():
    """Each line of a list is a test file, a node id, or --deselect with a node id (the shell splits the words: no
    spaces inside an argument, no quotes)."""
    for p in sorted(glob.glob(os.path.join(ROOT, "tests", "ci_*.txt"))):
        if p.endswith("ci_excluded.txt"):
            continue
        for line in _list_text(os.path.basename(p)).splitlines():
            words = line.split()
            if not words:
                continue
            if words[0] == "--deselect":
                words = words[1:]
                assert len(words) == 1 and "::" in words[0], (p, line)
            assert len(words) == 1 and re.fullmatch(r"tests/test_\w+\.py(::[\w\[\]-]+)?", words[0]), (p, line)


def test_windows_known_failures_name_tests_that_exist():
    """tests/windows_known_failures.txt (skipped on Windows by tests/conftest.py) names test functions that exist, each
    once and with a reason (parsed here as conftest._windows_known does: node id, two spaces, the reason)."""
    seen = set()
    with open(os.path.join(ROOT, "tests", "windows_known_failures.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            node, _, why = line.partition("  ")
            node = node.strip()
            path, _, name = node.partition("::")
            assert why.strip() and re.fullmatch(r"tests/test_\w+\.py", path) and name, line
            assert node not in seen, f"listed twice: {node}"
            seen.add(node)
            src = open(os.path.join(ROOT, path), encoding="utf-8").read()
            assert re.search(rf"^def {re.escape(name.split('[', 1)[0])}\(", src, re.M), node
    assert seen
