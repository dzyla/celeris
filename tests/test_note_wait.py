# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""scheduler.note_wait writes a job's 'waiting for' note only while it is queued: a second dashboard's claim of a job
the first had just started ("it already holds its GPU") left that note on the running job's card."""
from celeris import scheduler
from celeris.project import Project


def test_note_only_while_queued(tmp_path):
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("Class2D", dict(n_classes=2), [], "a")
    p.set_status(j, "queued", {})
    scheduler.note_wait(p, p.job(j.id), "GPU 0: job 007")
    assert p.summary_of(p.job(j.id)).get("gpu_wait") == "GPU 0: job 007"
    k = p.new_job("Class2D", dict(n_classes=2), [], "b")
    p.set_status(k, "running", {})
    scheduler.note_wait(p, p.job(k.id), "it already holds its GPU")
    assert "gpu_wait" not in p.summary_of(p.job(k.id))
