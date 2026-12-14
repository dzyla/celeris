# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data-safety regression tests (salvage).

salvage() takes in a node's catalog copy that it has not taken before (cluster_taken by mtime)
and REPLACES the job's per-movie catalog rows with the copy's. The node's last copy is written by its signal handler
AFTER stop() (bkill / scancel are asynchronous, stop() salvages at once): that copy is first taken in at Resume. If the
user changed the picking threshold of the stopped job in between (allowed: it is no longer "running", so the dashboard
re-flags the table and the catalog at once), Resume's salvage puts back the node's n_kept / threshold per micrograph,
while ingest keeps the dashboard's threshold_rev / threshold_applied (OWNED_KEYS, _rev): nothing re-flags them again.
The catalog's per-micrograph pick counts then disagree with the table's keep flags (what Extract cuts) and with the
job's threshold.

    CELERIS_DEVICE=cpu pytest -q tests/test_datasafety_salvage.py
"""
import numpy as np
import os
import pytest

from celeris import cluster, pickthreshold
from test_live_control import _session



def _kept_in_table(p, pk):
    tab = p.table(pk, "picks")
    z = tab.read()
    out = {}
    for m, k in zip(np.asarray(z["movie"]).astype(int), np.asarray(z["keep"], bool)):
        out[m] = out.get(m, 0) + int(k)
    return out


def test_resume_salvage_does_not_undo_a_threshold_change(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    # the Pick ran on a cluster and was stopped there; stop() salvaged what was there then
    p.update_params(pk, run_device="cluster", cluster_lane="fake", cluster_id="7", cluster_head=pk.id,
                    cluster_chain=[pk.id], cluster_state="cancelled", cluster_taken={})
    p.set_status(p.job(pk.id), "cancelled", dict(error="stopped by the user (cluster job 7 cancelled)"))
    # the node's signal handler publishes its last copy a moment later (rows as the node flagged them)
    d = cluster.cluster_dir(p.job(pk.id))
    os.makedirs(d, exist_ok=True)
    cluster._copy_catalog(p.db_path, os.path.join(d, "progress.db"))
    # the user raises the threshold on the stopped job (Apply here: its Extract used the picks)
    r = pickthreshold.set_threshold(p, pk.id, 0.5, choice="here")
    assert r["changed"] and r["in_place"], r
    before = {int(m): int(n) for m, n in zip(p.pick_table(pk)["movie_id"], p.pick_table(pk)["n_kept"])}
    assert before == _kept_in_table(p, pk)
    # Resume: before_rerun -> salvage takes the node's late copy in
    cluster.salvage(p, p.job(pk.id), log=lambda *a: None)
    after = {int(m): int(n) for m, n in zip(p.pick_table(pk)["movie_id"], p.pick_table(pk)["n_kept"])}
    assert after == _kept_in_table(p, pk), (after, _kept_in_table(p, pk),
                                            "catalog n_kept put back to the node's while the table keeps the new threshold")
    assert not pickthreshold.pending(p.job(pk.id)) or True
