# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editor's cache files (data/NNN/model_edit: topology.pkl, base_numbers.pkl, now_numbers.pkl, ncs_file.pkl)
are read by safeload.pickle_load: arrays, plain values and the two classes they were written with. They were read by
pickle.load - a file planted in a job folder of a group-shared project ran whatever it named in the process of the
user who opened the Edit tab (ncs_file.pkl: in the dashboard itself).

    CELERIS_DEVICE=cpu pytest -q tests/test_model_cache_files.py
"""
import os
import pickle

import numpy as np
import pytest
import torch

from celeris import modelncs as ncs
from celeris import modeltools as mt
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import restraints as rs
from celeris import safeload

from test_modelrefine import APIX, SILENT, frag, synth

torch.set_num_threads(2)


class _Planted:
    """A pickle that makes a folder when loaded (what os.system would be for an attacker)."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def test_restricted_load_takes_arrays_and_refuses_callables(tmp_path):
    good = dict(key="k", a=np.arange(6, dtype=np.float32).reshape(2, 3), s=np.float64(2.5), names=np.array(["CA", "N"]),
                obj=np.array(["x", None], dtype=object), t=(1, "two", 3.0), st={1, 2}, b=np.bool_(True))
    p = str(tmp_path / "good.pkl")
    for proto in (4, pickle.HIGHEST_PROTOCOL):               # (the caches are written with the highest)
        with open(p, "wb") as f:
            pickle.dump(good, f, protocol=proto)
        with open(p, "rb") as f:
            back = safeload.pickle_load(f)
        assert np.array_equal(back["a"], good["a"]) and back["s"] == 2.5 and list(back["names"]) == ["CA", "N"]
        assert back["t"] == good["t"] and back["st"] == {1, 2} and back["obj"][1] is None
    marker = str(tmp_path / "ran")
    for bad in (_Planted(marker), dict(key="k", T=_Planted(marker)), [np.arange(3), _Planted(marker)]):
        with open(p, "wb") as f:
            pickle.dump(bad, f)
        with open(p, "rb") as f, pytest.raises(pickle.UnpicklingError, match="not allowed"):
            safeload.pickle_load(f, (rs.Topology, mv.Model))
        assert not os.path.exists(marker)


def test_editor_caches_survive_and_planted_ones_are_made_again(tmp_path):
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    _v, o = synth(m)
    path, cache = str(tmp_path / "m.cif"), str(tmp_path / "topology.pkl")
    mv.write_cif(path, m)
    T = mz._topology_cached(path, cache, log=SILENT)
    kept = mt._read_store(cache)                           # the cache reads back as what was written
    assert isinstance(kept.get("T"), rs.Topology) and kept["T"].n == T.n and np.array_equal(kept["T"].atom_res, T.atom_res)
    marker = str(tmp_path / "ran")
    with open(cache, "wb") as f:                           # a planted cache: not run, read as none, made again
        pickle.dump(dict(key="x", T=_Planted(marker)), f)
    assert mt._read_store(cache) == {} and not os.path.exists(marker)
    T2 = mz._topology_cached(path, cache, log=SILENT)
    assert T2.n == T.n and isinstance(mt._read_store(cache).get("T"), rs.Topology) and not os.path.exists(marker)
    # the copies' cache of a model file
    out = ncs.from_file(path, o, APIX, str(tmp_path))
    kf = os.path.join(str(tmp_path), ncs.FILE_CACHE)
    assert os.path.exists(kf)
    with open(kf, "rb") as f:
        key, _ = safeload.pickle_load(f)
    assert ncs._read_kept(kf, key) is not None
    with open(kf, "wb") as f:
        pickle.dump((key, _Planted(marker)), f)
    assert ncs._read_kept(kf, key) is None and not os.path.exists(marker)
    ncs._FILE_CACHE.clear()
    assert ncs.from_file(path, o, APIX, str(tmp_path)).keys() == out.keys() and not os.path.exists(marker)
