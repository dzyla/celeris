# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

import numpy as np
import torch


def test_context_respects_trace_boundaries():
    from celeris.structor_context import windows

    ids = windows(np.array([4, 4, 5, 5, 5, 6]), radius=2)
    assert ids.tolist() == [
        [-1, -1, 0, 1, -1],
        [-1, 0, 1, -1, -1],
        [-1, -1, 2, 3, 4],
        [-1, 2, 3, 4, -1],
        [2, 3, 4, -1, -1],
        [-1, -1, 5, -1, -1],
    ]
    assert windows(np.array([], int)).shape == (0, 5)


def test_training_targets_follow_bonds_and_ignore_unmatched_sites():
    from training.structor.context_data import targets

    pos = np.array([[0.0, 0, 0], [3.8, 0, 0], [7.6, 0, 0], [11.4, 0, 0]])
    data = {"t_ca": pos, "t_aa": np.arange(4), "t_nxt": np.array([1, 2, -1, -1])}
    pred = pos.copy()
    pred[0, 0] += 0.4
    pred[-1, 1] += 4
    out = targets(pred, np.repeat(np.eye(3)[None], 4, 0), np.zeros(4, int), data)
    assert out["letters"][1].tolist() == [-1, 0, 1, 2, -1]
    assert (out["letters"][-1] == -1).all()
    assert out["quality"][:, 3].tolist() == [1, 1, 0, 0]
    np.testing.assert_allclose(out["shift"][0], [-0.4, 0, 0])


def test_network_batches_cannot_cross_fragment_boundaries():
    from celeris import structor_context as ctx

    torch.manual_seed(0)
    x = np.random.default_rng(1).normal(size=(9, 409)).astype("f")
    x[:, 2:23] = 1 / 21
    chain = np.repeat([0, 1, 2], 3)
    for mode, width in (("fragment", 7), ("sequence", 101)):
        model = ctx.ContextNet(mode).eval()
        out = ctx.infer(model, x, chain)
        assert out.shape == (9, width)
        y = x.copy()
        y[3:] *= 10
        np.testing.assert_allclose(ctx.infer(model, y, chain)[:3], out[:3], atol=1e-6)
        assert ctx.infer(model, x[:0], chain[:0]).shape == (0, width)


def test_rescue_splits_rejected_sites_and_keeps_fixed_coordinates():
    from celeris import structor_context as ctx

    xyz = np.zeros((10, 3))
    xyz[:, 0] = np.arange(10) * 3.8
    base = xyz[:2].copy()
    q = np.ones((10, 4))
    q[5, :] = 0
    q[7, 3] = 0
    runs = ctx.recover(base, xyz, np.zeros(10, int), q, minimum=2)
    assert runs == [[2, 3, 4], [6, 7], [8, 9]]
    np.testing.assert_array_equal(xyz[:2], base)
    assert ctx.recover(base, xyz, np.zeros(10, int), q, minimum=3) == [[2, 3, 4]]


def test_sequence_evidence_ignores_missing_and_nonstandard_letters():
    from celeris import structor_context as ctx

    odds = np.zeros((2, 5, 20))
    odds[:, 2, 0] = 2
    odds[:, 3, 1] = 1
    idx = np.array([0, 1, -1, 0])
    scores = ctx.window_scores(odds, idx)
    assert scores.shape == (2, 4)
    assert scores[0, 0] > scores[0, 3] and scores[0, 2] == 0


def test_both_losses_finite_for_missing_sites_and_correct_windows():
    from celeris.structor_context import ContextNet
    from training.structor.context_train import objective

    for task in ("sequence", "fragment"):
        m = ContextNet(task)
        x = torch.randn(12, 5, 409)
        x[:, :, 2:23] = 1 / 21
        scores = m(x, torch.ones(12, 5, dtype=torch.bool))
        for k in (-1, 2):
            labels = torch.full((12, 5), k)
            loss = objective(task, scores, labels, torch.zeros(12, 4), torch.zeros(12, 3))
            assert torch.isfinite(loss)
            loss.backward(retain_graph=True)
            assert all(torch.isfinite(p.grad).all() for p in m.parameters())


def test_context_outputs_keep_layers_disjoint_and_point_suggestions_unlinked():
    from celeris import structor_context as ctx

    base = np.array([[0.0, 0.0, 0.0]])
    cloud = np.zeros((7, 3))
    cloud[:, 0] = np.arange(7) * 3.8
    chain = np.array([0, 0, 0, 1, 1, 2, 2])
    q = np.ones((7, 4))
    q[5, 3] = 0
    q[6, 2] = 0.65
    b2 = {"ca": cloud[:4], "chain": np.zeros(4, int)}
    paired, runs, singles = ctx.layers(base, cloud, chain, q, b2)
    assert paired == [[1, 2, 3]]
    assert runs == []
    assert singles == [[4], [5]]
    assert ctx.layers(base, cloud, chain, q) == ([], [[1, 2], [3, 4]], [[5]])
    assert ctx.layers(base, cloud[:0], chain[:0], q[:0]) == ([], [], [])


def test_context_register_splits_long_jumps_and_keeps_base_numbering():
    from celeris import structor_context as ctx

    chain = np.array([0, 0, 0, 1])
    ca = np.zeros((4, 3))
    ca[:, 0] = [0, 3.8, 13, 16.8]
    assert ctx.groups(chain) == [[0, 1, 2], [3]]
    assert ctx.groups(ctx.sequence_chain(ca, chain)) == [[0, 1], [2], [3]]
    assert ctx.groups(ctx.sequence_chain(ca[:0], chain[:0])) == []


def test_context_cli_refuses_incomplete_sequence_and_shared_outputs(tmp_path):
    import pytest

    from training.structor.context_apply import main

    common = ["in.map", str(tmp_path / "base.cif"), "--resolution", "4.3"]
    with pytest.raises(SystemExit) as exc:
        main(common + ["--fasta", "a.fa"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(common + ["--extras", common[1], "--fragment-model", "model.pt"])
    assert exc.value.code == 2


def test_context_register_table_can_be_joined_to_base(tmp_path):
    import csv

    from training.structor.context_apply import write_assignment

    output = tmp_path / "seq.tsv"
    write_assignment(output, [[0, 1], [2]], (["1", "", "2"], [0, -1, 1], [7, 0, 5]))
    with output.open() as f:
        records = list(csv.reader(f, delimiter="\t"))
    assert records[1:] == [["A", "1", "1", "1", "7"], ["A", "2", "", "", ""], ["B", "1", "2", "2", "5"]]
