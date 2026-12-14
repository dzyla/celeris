# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Evaluation safeguards: disjoint splits, validation-only thresholds, ties, labels and matched updates."""
import json
import sqlite3

import numpy as np
import pytest
import torch

from celeris import picknet as pn
from scripts.picking import architecture_eval as ev


def test_whole_micrograph_split_is_frozen_and_disjoint():
    split = ev.split_ids(range(24))
    assert split == ev.split_ids(reversed(range(24)))
    assert len(set(split["train"]) | set(split["validation"]) | set(split["test"])) == 24
    assert not set(split["train"]) & set(split["validation"])
    assert not set(split["train"]) & set(split["test"])
    assert not set(split["validation"]) & set(split["test"])
    with pytest.raises(ValueError):
        ev.split_ids(range(8))


def test_threshold_is_selected_at_complete_tied_groups():
    row = dict(xy=np.array([[10., 10.], [30., 30.], [50., 50.]]), score=np.array([.9, .7, .7]),
               reference=np.array([[10., 10.], [30., 30.]]), teacher=np.empty((0, 2)), negative=np.empty((0, 2)))
    threshold = ev.select_threshold([row], 10.)
    assert threshold == .7
    result = ev.summarize([row], 10., threshold)
    assert result["recall"] == 1 and result["precision"] == pytest.approx(2 / 3)
    assert result["ap"] == pytest.approx((1 + 2 / 3) / 2)


@pytest.mark.parametrize("variant", ["baseline", "compact_offsets"])
def test_training_budget_counts_successful_optimizer_steps(variant):
    image = torch.randn(64, 64)
    positive = np.array([[31.2, 30.7]])
    labels = pn.label_map(image.shape, 1., 24., positive)
    record = dict(image=image.half(), labels=torch.from_numpy(labels), positive=positive, wa=1., split="train")
    model, timing = ev.train_model(variant, [record], dict(name="synthetic", diameter_a=24.), 0, 3, batch=2, crop=32)
    assert timing["steps"] == 3 and timing["skipped_updates"] == 0
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_reviewed_label_reader_excludes_junk_and_keeps_sources_unchanged(tmp_path):
    root = tmp_path / "source"
    data = root / "jobs" / "005_manual" / "data"
    data.mkdir(parents=True)
    state = dict(mics={}, junk={})
    catalog = root / "catalog.db"
    db = sqlite3.connect(catalog)
    db.execute("create table jobs(id integer, type text, name text, params text)")
    db.execute("insert into jobs values(2,'MotionCtf','002_mc',?)", (json.dumps(dict(kv=300., cs_mm=2.7, amp_contrast=.1)),))
    db.execute("insert into jobs values(5,'ManualPick','005_manual',?)", (json.dumps(dict(micrographs=2, diameter_a=24.)),))
    db.execute("create table micrographs(job_id integer,movie_id integer,path text,apix real,ny integer,nx integer,defocus_u real,defocus_v real,defocus_angle real,ctf_fit_res real)")
    for i in range(9):
        (root / f"m{i}.mrc").write_bytes(b"read-only fixture")
        db.execute("insert into micrographs values(2,?,?,1.,64,64,10000.,10000.,0.,5.)", (i, f"m{i}.mrc"))
        state["mics"][str(i)] = dict(state="reviewed", picks=[[24., 24., 0], [40., 40., 1]], rejected=[[24.1, 24.2], [56., 56.]])
        state["junk"][str(i)] = [[40., 40.]]
    db.commit(); db.close()
    path = data / "j005_manualpick.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    original = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    spec = dict(root=str(root), catalog=str(catalog), manual_job=5)
    rows, pos, neg, _, _, source = ev.source_annotations(spec, tmp_path / "experiment")
    assert len(rows) == 9 and source == "reviewed_boxer_annotations"
    np.testing.assert_array_equal(pos[0], [[24., 24.]])
    np.testing.assert_array_equal(neg[0], [[40., 40.], [56., 56.]])
    assert original == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="outside"):
        ev.prepare_dataset(spec, root / "experiment", "cpu")
