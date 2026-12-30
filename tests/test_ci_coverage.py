# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every tests/test_*.py file is either run by a CI job or listed in tests/ci_excluded.txt with the reason it is not
(gpu / slow / needs data / browser ...), so a new test file cannot silently stay out of CI. The jobs of every
.github/workflows/*.yml file count; their lists are tests/ci_*.txt (read by `pytest -q $(sed 's/#.*//' tests/ci_x.txt)`),
and the released workflow, tests.yml, runs every list, so a release tree (which has no self-hosted workflow) runs them
all too. Per file only: a file a list names by node ids (file.py::test) counts as run, though a test added to it later
runs in CI only when its node id is added too.

A list named tests/ci_<name>_local.txt holds tests that GitHub's hosted runners cannot run reliably (browser tests that
need a GPU-backed or faster browser than software rendering on 4 vCPU): it is run on our machines, never by tests.yml,
and its tests count as run whether or not a workflow names it (a release tree has no self-hosted workflow). Each of its
tests is left out of its hosted list, tests/ci_<name>.txt (a whole file not named there, a node id --deselect'ed there),
so every test runs in one of the two."""
import glob
import os
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")
SHIPPED = os.path.join(WORKFLOWS, "tests.yml")
SELF_HOSTED = os.path.join(WORKFLOWS, "tests-self-hosted.yml")     # (not in a release: .gitattributes export-ignore)
EXCLUDED = os.path.join(ROOT, "tests", "ci_excluded.txt")
LIST_REF = re.compile(r"tests/(ci_\w+\.txt)")
LOCAL_SUFFIX = "_local.txt"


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


def _local_lists() -> list:
    """The lists of tests run on our machines only (tests/ci_*_local.txt)."""
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "tests", "ci_*" + LOCAL_SUFFIX)))


def _local_names() -> set:
    return {n for lst in _local_lists() for n in _names(_list_text(lst))}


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


def _listed() -> set:
    """Test files run by a workflow or by a list run on our machines."""
    return _in_workflow() | _local_names()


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
    listed, excluded = _listed(), _excluded()
    missing = sorted(_test_files() - listed - set(excluded))
    assert not missing, ("test files in no CI list and not in tests/ci_excluded.txt (add each to a tests/ci_*.txt list, "
                         f"or exclude it with a reason): {missing}")


def test_exclusions_are_current():
    """An excluded file exists and is not also run by CI (a stale or contradictory line)."""
    listed, excluded, files = _listed(), _excluded(), _test_files()
    gone = sorted(set(excluded) - files)
    both = sorted(set(excluded) & listed)
    assert not gone, f"ci_excluded.txt lists files that do not exist: {gone}"
    assert not both, f"ci_excluded.txt lists files that a CI job runs: {both}"


def test_workflow_names_only_existing_files():
    gone = sorted(_listed() - _test_files())
    assert not gone, f"the CI lists name test files that do not exist: {gone}"


def test_lists_exist_and_the_released_workflow_runs_every_one():
    """Every tests/ci_*.txt list a workflow names exists, and tests.yml (the workflow a release ships) runs each list but
    the local ones (tests/ci_*_local.txt, run on our machines: the self-hosted workflow runs each, when it is there), so
    a release tree's CI covers the same files as the development repository's hosted CI."""
    paths = sorted(glob.glob(os.path.join(WORKFLOWS, "*.yml")))
    used, shipped, local = _lists_used(paths), _lists_used([SHIPPED]), set(_local_lists())
    lists = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "tests", "ci_*.txt"))} - {"ci_excluded.txt"}
    assert used and not used - lists, f"workflows name lists that do not exist: {sorted(used - lists)}"
    assert not lists - local - shipped, f"lists tests.yml does not run: {sorted(lists - local - shipped)}"
    assert not shipped & local, f"tests.yml runs lists meant for our machines only: {sorted(shipped & local)}"
    if os.path.exists(SELF_HOSTED):
        missed = local - _lists_used([SELF_HOSTED])
        assert not missed, f"local lists tests-self-hosted.yml does not run: {sorted(missed)}"
    assert _in_workflow() - _in_workflow([SHIPPED]) <= _local_names(), sorted(_in_workflow() - _in_workflow([SHIPPED]))


def _hosted_and_local():
    """(hosted list, local list) name pairs: tests/ci_x.txt and tests/ci_x_local.txt."""
    return [(lst[:-len(LOCAL_SUFFIX)] + ".txt", lst) for lst in _local_lists()]


def _test_functions(path) -> set:
    """The module-level test functions of a test file, async ones too (a list's node ids name those)."""
    import ast
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")}


def test_local_tests_are_left_out_of_their_hosted_list():
    """A test of a local list runs in one place: a file listed there whole is not in the hosted list at all, and a node
    id listed there is --deselect'ed in the hosted list, which names its file whole (so the file's other tests run
    there). Every --deselect of the hosted list is a test the local list runs; pytest deselects by prefix, so each names
    an existing test function and, unless it names one parametrization, no other function's name begins with it (a test
    added later under a longer name would be dropped from both lists)."""
    from tests.ci_shard import entries
    assert _hosted_and_local(), "no local list (tests/ci_*_local.txt)"
    for hosted, local in _hosted_and_local():
        assert os.path.exists(os.path.join(ROOT, "tests", hosted)), (local, hosted)
        h_tests, h_des = entries(os.path.join(ROOT, "tests", hosted))
        l_tests, l_des = entries(os.path.join(ROOT, "tests", local))
        des = {w.split("=", 1)[1] if "=" in w else w for w in h_des if w != "--deselect"}
        assert not l_des, f"{local}: no --deselect lines in a local list"
        h_files = {t.split("::", 1)[0] for t in h_tests}
        for t in l_tests:
            if "::" in t:
                assert t in des and t not in h_tests, f"{t} (in {local}) is not --deselect'ed in {hosted}"
                f = t.split("::", 1)[0]
                assert f in h_tests, f"{t}: {hosted} does not name {f} whole (its other tests would run in neither list)"
            else:
                assert t not in h_files, f"{t} is listed whole in {local} and also in {hosted}"
        assert des <= set(l_tests), f"{hosted} deselects tests {local} does not run: {sorted(des - set(l_tests))}"
        for d in sorted(des):
            f, _, name = d.partition("::")
            fn, funcs = name.split("[", 1)[0], _test_functions(f)
            assert fn in funcs, f"--deselect {d}: {f} has no test function {fn}"
            assert "[" not in name or name.endswith("]"), f"--deselect {d}: a parametrization is named whole, [...]"
            longer = sorted(x for x in funcs if x != fn and x.startswith(fn)) if "[" not in name else []
            assert not longer, f"--deselect {d} also drops {longer} (pytest deselects by node id prefix)"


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
