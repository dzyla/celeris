# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Chains a map does not hold (chainsupport.py) and the settings that leave them out (FitModel / RefineModel / ModelMorph
`drop_chains`), on the CPU with synthetic maps of a known answer:

    - a two-chain model (a real fragment and a turned copy 30 A away) in a map made from one chain: the other is
      "absent" and suggested; in the map of both nothing is suggested; split() names what it refuses;
    - the editor's worker op `chains` gives the same numbers for the edited model, and after the chain is deleted the
      list has one chain;
    - RefineModel with drop_chains "C" refines chain B alone, with "auto" leaves out the absent chain by itself, and
      reports the per-chain numbers (summary chain_support) either way;
    - FitModel with drop_chains auto: a globule with a second chain the map does not hold is docked whole, the absent
      chain found, then docked again without it (summary drop_chains_auto), the placement right.

    CELERIS_DEVICE=cpu pytest -q tests/test_chain_support.py
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import chainsupport as cs
from celeris import modelval as mv
from celeris import modelzone as mz

from test_model_delete import _heavy
from test_modelrefine import APIX, RES, SILENT, frag

torch.set_num_threads(2)


def _box(m, pad=16.0):
    n = int((np.ptp(m.xyz, axis=0).max() + 2 * pad) / APIX) // 2 * 2
    return n, m.xyz.mean(0) - (n // 2) * APIX


def _map(m, n, o, noise=0.05, seed=2):
    from celeris.modelfit import lowpass
    v = lowpass(mv.model_map(m, n, APIX, o), APIX, RES)
    g = torch.Generator(device=v.device).manual_seed(seed)
    return (v + noise * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()


@pytest.fixture(scope="module")
def two():
    m = _heavy(frag("protein"))
    c = m.xyz.mean(0)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = (m.xyz - c) @ R.T + c + [30.0, 0.0, 0.0]
    y.chain = np.full(len(m), "C", dtype=m.chain.dtype)
    both = mz.cat_models([m, y])
    n, o = _box(both)
    return dict(both=both, B=m, n=n, o=o, v_b=_map(m, n, o), v_both=_map(both, n, o))


def test_absent_chain_is_suggested(two):
    S = cs.measure(two["v_b"], two["both"], APIX, two["o"], RES)
    by = {r["chain"]: r for r in S["chains"]}
    assert S["suggest"] == ["C"] and by["B"]["verdict"] == "ok" and by["C"]["verdict"] == "absent", cs.text(S)
    assert by["B"]["cc"] > 0.8 and by["B"]["inclusion"] > 0.9 and by["C"]["inclusion"] < 0.1 and by["C"]["density"] < 0.1
    S2 = cs.measure(two["v_both"], two["both"], APIX, two["o"], RES, q=False)
    assert S2["suggest"] == [] and all(r["verdict"] == "ok" for r in S2["chains"]), cs.text(S2)
    assert cs.resolve_drop("auto", S) == ["C"] and cs.resolve_drop("B, C", S) == ["B", "C"]
    assert set(cs.split(two["both"], "", "C").chain.astype(str)) == {"B"}
    with pytest.raises(ValueError, match="not in the model"):
        cs.split(two["both"], "", "Z")
    with pytest.raises(ValueError, match="leaves no chain"):
        cs.split(two["both"], "B", "B")
    with pytest.raises(ValueError, match="measure the chains first"):
        cs.split(two["both"], "", "auto")


def test_editor_chain_list_follows_the_edit(two, tmp_path):
    eng = mz.ZoneEngine(two["both"], two["v_b"], APIX, two["o"], RES, 10.0, device=torch.device("cpu"), log=SILENT)
    eng.edit_path = str(tmp_path)
    j = SimpleNamespace(data_path=str(tmp_path))
    h = lambda op, **q: mz._handle(None, j, eng, op, q)          # noqa: E731
    out = h("chains")["chains"]
    assert out["suggest"] == ["C"] and [r["chain"] for r in out["chains"]] == ["B", "C"]
    h("delete_residues", chains=out["suggest"])
    out2 = h("chains")["chains"]
    assert [r["chain"] for r in out2["chains"]] == ["B"] and out2["suggest"] == []
    h("undo")
    assert h("chains")["chains"]["suggest"] == ["C"]


def _project(tmp_path, two):
    from celeris.project import Project
    from test_modelrefine import _map_job
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(two["both"], np.arange(len(two["both"])))
    y.xyz = two["both"].xyz - two["o"]
    mv.write_cif(p.abs("two.cif"), y)
    return p, _map_job(p, two["v_b"])


@pytest.mark.parametrize("drop", ["C", "auto"])
def test_refine_model_drop_chains(two, tmp_path, drop):
    from celeris import jobs
    p, rj = _project(tmp_path, two)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="two.cif", drop_chains=drop, rotamers=False, adp=False,
                                                            build_side_chains=False, validate=False))
    s = jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    got = mv.read_model(p.job(j.id).find("fitted.cif"))
    assert sorted(set(got.chain.astype(str))) == ["B"]
    cs_ = s["chain_support"]
    assert [r["chain"] for r in cs_["chains"]] == (["B", "C"] if drop == "auto" else ["B"])
    if drop == "auto":
        assert cs_["dropped"] == ["C"] and cs_["suggest"] == ["C"]


def test_fit_model_drop_chains_auto(tmp_path):
    """Two globules as chains A and X 6 A apart; the map holds A alone. drop_chains auto docks both, finds X absent,
    docks A alone: within 1 A of the truth; without drop_chains the warning names X and nothing is dropped."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    from test_modelfit import APIX as FA, N, _cat, _map as fmap, _rot, globule
    a = globule(160, seed=4, rad=16.0)
    x = globule(90, seed=5, rad=12.0, chain="X")
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0))
    x = mv.moved(x, np.eye(3), -x.xyz.mean(0) + [34.0, 0.0, 0.0])
    truth = mv.moved(_cat(a, x), _rot(3), (N // 2) * FA + np.array([-6.0, 2.0, 1.0]))
    tA = mv.subset(truth, truth.chain.astype(str) == "A")
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "a_only")
    v = torch.as_tensor(fmap(tA, N, FA, seed=3))
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), v, FA)
    p.set_status(rj, "finished", dict(resolution_a=4.0, box=N, apix=FA))
    mv.write_cif(p.abs("ax.cif"), mv.moved(_cat(a, x), _rot(8), [3.0, -2.0, 5.0]))
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="ax.cif", drop_chains="auto", validate=False, copies="1"))
    s = jobs.registry()["FitModel"].run(p, j, log=SILENT)
    assert s["drop_chains_auto"]["dropped"] == ["X"], s.get("drop_chains_auto")
    got = mv.read_model(p.job(j.id).find("fitted.cif"))
    assert len(got) == len(a)
    ca = got.name.astype(str) == "CA"
    tca = tA.name.astype(str) == "CA"
    assert np.sqrt(((got.xyz[ca] - tA.xyz[tca]) ** 2).sum(1).mean()) < 1.0
    j2 = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="ax.cif", validate=False, copies="1"))
    s2 = jobs.registry()["FitModel"].run(p, j2, log=SILENT)
    assert s2["chain_support"]["suggest_input"] == ["X"] and "drop_chains_auto" not in s2
    assert any("X" in w and "drop_chains" in w for w in s2["warnings"])


def test_exemplar_drop_chains(two, tmp_path, monkeypatch):
    """exemplar MAP MODEL: the suggestion only said without --drop-chains; --drop-chains C / auto edit chain B alone
    (model_chains.cif / model_kept.cif); another choice of chains is another session."""
    from celeris import exemplar
    from celeris.maputil import write_mrc
    from celeris.project import Project
    monkeypatch.chdir(tmp_path)
    write_mrc(str(tmp_path / "map.mrc"), two["v_b"], APIX)
    y = mv.subset(two["both"], np.arange(len(two["both"])))
    y.xyz = two["both"].xyz - two["o"]
    mv.write_cif(str(tmp_path / "two.cif"), y)
    said = []
    d = exemplar.start(str(tmp_path / "map.mrc"), str(tmp_path / "two.cif"), resolution=RES, place="none", name="all",
                       log=said.append)
    assert any("chain C have no density" in x and "--drop-chains" in x for x in said), said
    chains = lambda d: sorted(set(mv.read_model(Project(d["root"]).job(d["jobs"]["edit"]).find("fitted.cif")).chain.astype(str)))  # noqa: E731
    assert chains(d) == ["B", "C"]
    for how in ("C", "auto"):
        d = exemplar.start(str(tmp_path / "map.mrc"), str(tmp_path / "two.cif"), resolution=RES, place="none", name=how,
                           drop_chains=how, log=SILENT)
        assert chains(d) == ["B"], how
    assert exemplar.read_session(d["root"])["dropped_chains"] == ["C"]
    import pytest as _pt
    with _pt.raises(SystemExit):
        exemplar.start(str(tmp_path / "map.mrc"), str(tmp_path / "two.cif"), resolution=RES, place="none", name="auto",
                       log=SILENT)
