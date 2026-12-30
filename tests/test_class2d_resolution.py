# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The CLI's model.star carries the per-class resolution of a 2D classification (Classifier2D.class_res) under
rlnEstimatedResolution and no search step under rlnAccuracyRotations (CPU, ~1 min).

    CELERIS_DEVICE=cpu pytest -q tests/test_class2d_resolution.py
"""
import numpy as np
import pytest

from celeris import gpu


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    if not gpu.count():
        pytest.skip("needs a GPU (or CELERIS_DEVICE=cpu)")
    from test_class2d_null import _classify
    return _classify(tmp_path_factory.mktemp("c2d"), True)


def test_model_star_carries_the_class_resolution_not_the_search_step(session, tmp_path):
    from celeris.cli import write_outputs
    from celeris.star import read_star
    write_outputs(str(tmp_path / "out"), session.clf, session.src, session.path, "none")
    m = read_star(str(tmp_path / "out" / "model.star"))["model_classes"]
    assert "rlnAccuracyRotations" not in m.columns          # RELION's label for an estimated accuracy, not the step
    np.testing.assert_allclose(m["rlnEstimatedResolution"].to_numpy(), session.clf.class_res.numpy(), rtol=1e-5)
