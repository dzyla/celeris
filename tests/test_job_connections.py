# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every connection between job types, fixed (docs/job-inputs.md "Connection audit").

scripts/job_connections_audit.py builds a synthetic project with one finished job of every registered type
(tests/fidelity_project.build_all) and tries every producer in every input of every job type: is it listed by the
chooser (jobinputs.candidates), can it be made (jobs.new_job), does the made job read the right images / poses / map /
mask. tests/data/job-connections.csv holds each cell's verdict; this test runs the audit again and compares, so a changed
list of types, a new holds rule or a new job type cannot open a hole unnoticed. A deliberate change: run
`python scripts/job_connections_audit.py` and commit the new tests/data/job-connections.csv with it.
"""
import csv
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
CSV = os.path.join(HERE, "data", "job-connections.csv")

# holes left on purpose (consumer, input, producer): reason
ALLOWED_HOLES: dict = {
    # The poses chooser lists jobs without looking at the particles input: a tilt-stack job is the right poses input for
    # subtomogram particles (their own poses) and is refused at make for single-particle images, with a reason in words.
    ("Modes3D", "poses", "TomoRefine3D"): "tilt-stack poses offered for single-particle images, refused at make",
    ("Modes3D", "poses", "TomoReconstructParticle"): "tilt-stack poses offered for single-particle images, refused at make",
    ("Modes3D", "poses", "TomoClass3D"): "tilt-stack poses offered for single-particle images, refused at make",
    # A merge takes two or more picking jobs: the audit gives each producer alone, which MergePicks refuses in words.
    **{("MergePicks", "picks", t): "one picking job alone is not a merge, refused at make with the reason"
       for t in ("Pick", "DeepPick", "ManualPick", "ReviewPicks", "ImportPicks", "MergePicks")},
}


@pytest.fixture(scope="module")
def audit():
    import job_connections_audit as jc
    with tempfile.TemporaryDirectory() as d:
        P = jc.build(os.path.join(d, "prj"))
        rows, bad = jc.Audit(P, log=lambda *a: None).run()
        yield jc, P, rows, bad


def test_every_job_type_is_in_the_matrix(audit):
    """A new job type needs a job in fidelity_project.build_all and rows in tests/data/job-connections.csv."""
    jc, P, rows, _ = audit
    reg = jc._reg()
    made = {j.type for j in P["J"].values()}
    assert not set(reg) - made, f"no synthetic job of {sorted(set(reg) - made)} in fidelity_project.build_all"
    with open(CSV, encoding="utf-8") as f:
        fixed = list(csv.DictReader(f))
    consumers = {r["consumer"] for r in fixed}
    producers = {r["producer"].split(":")[0] for r in fixed}
    takes = {t for t, sp in reg.items() if sp.inputs}          # an import takes nothing: a producer only
    missing = sorted((takes - consumers) | (set(reg) - producers))
    assert not missing, (f"{missing} not in tests/data/job-connections.csv: run scripts/job_connections_audit.py and "
                         f"commit its tables")


def test_verdicts_unchanged(audit):
    """Each cell's verdict as recorded in tests/data/job-connections.csv."""
    jc, _, rows, _ = audit
    with open(CSV, encoding="utf-8") as f:
        fixed = {(r["consumer"], r["input"], r["producer"]): r for r in csv.DictReader(f)}
    now = {(r["consumer"], r["input"], r["producer"]): r for r in rows}
    changed = [(k, fixed[k]["verdict"], now[k]["verdict"], now[k]["message"][:160])
               for k in sorted(set(fixed) & set(now)) if fixed[k]["verdict"] != now[k]["verdict"]]
    new, gone = sorted(set(now) - set(fixed)), sorted(set(fixed) - set(now))
    assert not changed and not new and not gone, (
        f"{len(changed)} verdicts changed, {len(new)} new cells, {len(gone)} cells gone "
        f"(run scripts/job_connections_audit.py if deliberate): {changed[:12]} {new[:6]} {gone[:6]}")


def test_no_holes(audit):
    """No crash, wrong reading, listed-but-refused, made-but-unlisted, accepted-without-holding or terse refusal."""
    jc, _, rows, bad = audit
    holes = [(r["consumer"], r["input"], r["producer"], jc.hole(r), r["message"][:160]) for r in rows
             if jc.hole(r) and (r["consumer"], r["input"], r["producer"]) not in ALLOWED_HOLES]
    assert not holes, holes[:20]
    assert not bad, f"next-step proposals that cannot be made: {bad[:6]}"
