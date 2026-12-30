# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A large stack file is read in pieces (sources.READ_PIECE_BYTES): the same rows in the same order and the same
images as read whole, and the 2D loader's spectra bit-identical. Read whole, a single 54 GB stack had to be in memory
before the first image reached the GPU."""
import mrcfile
import numpy as np
import torch

from celeris import sources
from celeris.engine import Classifier2D, Params
from celeris.sources import open_source


def _stacks(tmp_path, sizes, box=40):
    rng = np.random.default_rng(1)
    out = []
    for i, n in enumerate(sizes):
        f = str(tmp_path / f"s{i}.mrcs")
        with mrcfile.new(f) as m:
            m.set_data(rng.standard_normal((n, box, box)).astype(np.float32))
            m.voxel_size = 4.0
        out.append(f)
    return out


def _star(tmp_path, files, sizes):
    lines = ["data_particles", "loop_", "_rlnImageName", "_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle",
             "_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast", "_rlnDetectorPixelSize",
             "_rlnMagnification"]
    for f, n in zip(files, sizes):
        lines += [f"{k + 1}@{f} 15000 14000 10 300 2.7 0.1 4.0 10000" for k in range(n)]
    p = str(tmp_path / "p.star")
    open(p, "w").write("\n".join(lines) + "\n")
    return p


def _read(src, seed):
    rows, ims = [], []
    for r, d in src.chunks(threads=3, shuffle_seed=seed):
        rows.append(np.asarray(r))
        ims.append(np.asarray(d, np.float32))
    return rows, np.concatenate(rows), np.concatenate(ims)


def test_a_large_stack_is_read_in_pieces_in_file_order(tmp_path, monkeypatch):
    sizes = [300, 7, 120]
    star = _star(tmp_path, _stacks(tmp_path, sizes), sizes)
    whole_parts, whole_rows, whole = _read(open_source(star), seed=3)
    assert len(whole_parts) == 3                                    # (every file under the piece size: one yield each)
    monkeypatch.setattr(sources, "READ_PIECE_BYTES", 64 * 40 * 40 * 4)   # 64 images a piece
    parts, rows, ims = _read(open_source(star), seed=3)
    assert max(len(r) for r in parts) == 64 and len(parts) == 5 + 1 + 2
    assert np.array_equal(rows, whole_rows) and np.array_equal(ims, whole)


def test_the_loader_spectra_are_the_same_read_in_pieces(tmp_path, monkeypatch):
    sizes = [500, 140]
    star = _star(tmp_path, _stacks(tmp_path, sizes), sizes)
    prm = dict(diameter_a=120, max_res_a=12, n_iter=1, n_full_iter=1, polarity=1, seed=5)

    def load():
        clf = Classifier2D(open_source(star), Params(**prm), devices=[torch.device("cpu")], log=lambda *a: None)
        clf._wait_loaded(clf.N)
        return clf, clf._pool()
    a, pool_a = load()
    monkeypatch.setattr(sources, "READ_PIECE_BYTES", 50 * 40 * 40 * 4)
    b, pool_b = load()
    assert torch.equal(pool_a, pool_b)
    assert torch.equal(torch.as_tensor(a.data), torch.as_tensor(b.data))
