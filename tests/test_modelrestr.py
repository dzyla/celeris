# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model editor's restraints and NCS (modelrestr.py, modelncs.py; the Refine model page's Edit tab) and the page's
environment / ghost arithmetic (web/modelgeom.js, run with node), on a small real fragment and a two-chain copy of it in
their synthetic maps, on the CPU: the restraint term's gradient, restraints acting in a refinement, kept in state.json and
in a saved job, undo exact; NCS copies found and superposed, a range propagated onto a copy, live and undoable; the page's
"too close" pairs = modelgeom.heavy_contacts', its secondary structure = the worker's.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelrestr.py
"""
import json
import os
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch

from celeris import jobs
from celeris import modelgeom as mg
from celeris import modelncs as mn
from celeris import modelrestr as mrr
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth, _map_job
from test_modeltools import settle

torch.set_num_threads(2)
JS = os.path.join(os.path.dirname(mz.__file__), "web", "modelgeom.js")
NODE = shutil.which("node")


def _heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


@pytest.fixture(scope="module")
def case():
    m = _heavy(frag("protein"))
    v, o = synth(m)
    return m, v, o


@pytest.fixture(scope="module")
def pair():
    """The fragment (chain B) and a copy of it as chain C, turned 90 degrees about z and moved 30 A."""
    m = _heavy(frag("protein"))
    c = m.xyz.mean(0)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    y = replace(mv.subset(m, np.arange(len(m))), xyz=(m.xyz - c) @ R.T + c + [30.0, 0.0, 0.0],
                chain=np.full(len(m), "C", dtype=m.chain.dtype))
    both = mv.Model(*[np.concatenate([getattr(m, f), getattr(y, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")])
    v, o = synth(both)
    return both, v, o, R


def engine(case):
    m, v, o = case[:3]
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def test_restraint_term_gradient(case):
    """The robust distance term (user harmonic, reference and SS Geman-McClure) against central differences."""
    eng = engine(case)
    r = eng.nres // 2
    at = eng.T.res_atoms
    eng.restr.add(eng, int(at[r]["CA"]), int(at[r + 3]["CA"]), d0=4.0, sigma=0.2)       # off its distance: a pull
    eng.restr.set_reference(True, 1.0)
    eng.restr.make_ss(eng, True)
    z = eng.select([r], None, 10.0)
    s = eng.sub(z)
    assert s.E.extra is not None
    g = np.random.default_rng(3)
    x = torch.as_tensor(eng.x[s.L] + g.normal(scale=0.3, size=(len(s.L), 3)), dtype=torch.float64)
    i, j, d0, sg, w, al = (t.double() if t.is_floating_point() else t for t in s.E.extra)
    s.E.extra = (i, j, d0, sg, w, al)
    f = lambda y: s.E.terms(y)["restraints"]                                      # noqa: E731
    xg = x.clone().requires_grad_(True)
    f(xg).backward()
    atoms = torch.unique(torch.cat([i, j]))[:12]
    eps = 1e-5
    for a in atoms.tolist():
        for k in range(3):
            xp, xm = x.clone(), x.clone()
            xp[a, k] += eps
            xm[a, k] -= eps
            num = float((f(xp) - f(xm)) / (2 * eps))
            assert abs(num - float(xg.grad[a, k])) <= 1e-5 + 1e-5 * abs(num), (a, k, num, float(xg.grad[a, k]))


def test_restraint_pulls_and_undo_is_exact(case):
    """A user restraint at a new target moves its atoms there in a zone refinement; accept, undo and redo are exact."""
    eng = engine(case)
    r = eng.nres // 2
    a, b = int(eng.T.res_atoms[r - 2]["CA"]), int(eng.T.res_atoms[r + 2]["CA"])
    d = float(np.linalg.norm(eng.x[a] - eng.x[b]))
    eng.restr.add(eng, a, b, d0=d + 1.5, sigma=0.05)
    x0 = eng.x.copy()
    eng.refine([r - 2, r - 1, r, r + 1, r + 2], None, 6.0)
    eng.accept()
    d1 = float(np.linalg.norm(eng.x[a] - eng.x[b]))
    assert d1 > d + 0.8, (d, d1)
    x1 = eng.x.copy()
    eng.undo()
    assert np.array_equal(eng.x, x0)
    eng.redo()
    assert np.array_equal(eng.x, x1)
    t = mrr.handle(eng, "restraints", {})["restraints"]
    assert len(t["user"]) == 1 and abs(t["user"][0]["d"] - d1) < 1e-3 and t["user"][0]["z"] < 0


def test_restraint_ops_and_json():
    """Keys survive JSON; an old state without restraints loads empty; bad targets are refused."""
    R = mrr.Restraints({"user": [{"id": 4, "a": "A:1:CA", "b": "A:9:O", "d0": 3.0, "sigma": 0.1}],
                        "reference": {"on": True, "weight": 2.0}, "ss": {"on": True, "pairs": [["A:1:O", "A:5:N"]]}})
    assert R.next_id == 5 and not R.empty()
    back = mrr.Restraints(json.loads(json.dumps(R.to_json())))
    assert back.to_json() == R.to_json()
    assert mrr.Restraints(None).empty() and mrr.Restraints({}).counts()["user"] == 0
    R.change(4, d0=3.5)
    assert R.user[0]["d0"] == 3.5
    for bad in (dict(sigma=0), dict(sigma=-1), dict(d0=0.1), dict(d0=3.0, sigma=0)):    # (add's limits; nothing kept)
        with pytest.raises(ValueError, match="sigma"):
            R.change(4, **bad)
    assert (R.user[0]["d0"], R.user[0]["sigma"]) == (3.5, 0.1)
    R.delete(4)
    with pytest.raises(ValueError):
        R.delete(4)


def test_restraints_kept_in_state_and_saved_job(case, tmp_path):
    """state.json keeps them (a new worker goes on with them); Save writes them with the new job, which edits on with them."""
    from celeris.project import Project
    m, v, o = case
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    r = eng.nres // 2
    mz._handle(p, j, eng, "restraint_add", {"a": int(eng.T.res_atoms[r]["CA"]), "b": int(eng.T.res_atoms[r + 4]["CA"])})
    mz._handle(p, j, eng, "restraint_ss", {"on": True})
    eng.x[eng.select([r], None, 8.0)["moving"]] += 0.3
    eng.refine([r], None, 8.0)
    eng.accept()
    mz.save_state(j, eng)
    again = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert again.restr.to_json() == eng.restr.to_json() and len(again.restr.user) == 1
    st = json.load(open(os.path.join(mz.edit_dir(j), "state.json"), encoding="utf-8"))
    st.pop("restraints")                                      # an older state file
    json.dump(st, open(os.path.join(mz.edit_dir(j), "state.json"), "w", encoding="utf-8"))
    assert mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT).restr.empty()
    nj = mz.save_as_job(p, j, eng, "edited")
    s = jobs.registry()["RefineModel"].run(p, p.job(nj.id), log=SILENT)
    nj = p.job(nj.id)
    assert nj.find("edit_restraints.json") and s["edit_restraints"]["user"] == 1
    e3 = mz.open_engine(p, nj, device=torch.device("cpu"), log=SILENT)
    assert len(e3.restr.user) == 1 and e3.restr.ss["on"]


def test_old_job_sigma_factor_stays_in_its_engine(case, tmp_path):
    """An editor opened in this process on a RefineModel job of settings version 6 (refined at 1.5 x the library's
    sigmas) builds its topologies at 1.5 x - opened, its atoms' restraints built again, a copy for Fix all - and nothing
    else does: a topology built afterwards in the same process (a new RefineModel, Structor, another editor) has the
    1.0 x sigmas."""
    from celeris import fixall
    from celeris import restraints as rs
    from celeris.project import Project
    m, v, o = case
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    p.set_params(j, _remove=("restraint_sigma_scale", "target_angles_deg"), settings_version=6)   # (made before them)
    j = p.job(j.id)
    assert "restraint_sigma_scale" not in j.params and j.params["settings_version"] == 6
    lib = rs.build(m).bond_v[:, 1]                               # the 1.0 x sigmas of these atoms

    def ratio(T):
        return float(np.median(T.bond_v[:, 1] / lib))

    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    assert eng.sigma_scale == 1.5 and rs.SIGMA_SCALE == 1.0
    assert abs(ratio(eng.T) - 1.5) < 0.01
    assert abs(ratio(rs.build(eng.edited_model(np.float64))) - 1.0) < 1e-6           # built after the open: 1.0 x
    eng._retopo(eng.edited_model(np.float64))                    # built again inside the engine: its 1.5 x
    assert abs(ratio(eng.T) - 1.5) < 0.01 and rs.SIGMA_SCALE == 1.0
    cp = fixall.make_copy(eng, device="cpu")
    assert cp.sigma_scale == 1.5 and abs(ratio(cp.T) - 1.5) < 0.01
    assert abs(ratio(engine(case).T) - 1.0) < 1e-6                # another editor in the same process
    assert abs(ratio(rs.build(m)) - 1.0) < 1e-6 and not rs.user_key().endswith("s1.5")

    # at once on three threads: the old job's engine rebuilding (1.5 x), a plain build and a new engine's rebuild (1.0 x)
    # - each build sees its own factor all through (restraints._LOCK), and the process is at 1.0 x afterwards
    import threading
    new = engine(case)
    start, seen = threading.Barrier(3), {"old": [], "build": [], "new": []}

    def run(name, f):
        start.wait()
        for _ in range(12):
            seen[name].append(f())

    def old_rebuild():
        eng._retopo(eng.edited_model(np.float64))
        return ratio(eng.T)

    def new_rebuild():
        new._retopo(new.edited_model(np.float64))
        return ratio(new.T)

    th = [threading.Thread(target=run, args=a) for a in (("old", old_rebuild), ("build", lambda: ratio(rs.build(m))),
                                                         ("new", new_rebuild))]
    for t in th:
        t.start()
    for t in th:
        t.join(120)
    assert all(len(v_) == 12 for v_ in seen.values()), {k: len(v_) for k, v_ in seen.items()}
    assert max(abs(r - 1.5) for r in seen["old"]) < 0.01, seen["old"]
    assert max(abs(r - 1.0) for r in seen["build"] + seen["new"]) < 1e-6, (seen["build"], seen["new"])
    assert rs.SIGMA_SCALE == 1.0 and abs(ratio(rs.build(m)) - 1.0) < 1e-6


def test_ncs_found_and_propagated(pair):
    """Two copies: found, superposed (the known 90 degree turn), a range moved in one copy put on the other by the flank
    fit (back to the truth), and NCS propagation live: settles, accept is one edit, undo exact."""
    m, v, o, R = pair
    eng = engine(pair)
    N = mn.find(eng)
    assert len(N["groups"]) == 1 and sorted(N["groups"][0]["chains"]) == ["B", "C"]
    Rf, t, rmsd, n = N["groups"][0]["ops"]["B>C"]
    assert rmsd < 0.01 and n >= 20 and np.allclose(Rf, R, atol=1e-3)
    truth = eng.x.copy()
    g = N["groups"][0]
    k0 = len(g["cols"]["B"]) // 2
    src = [int(r) for r in g["cols"]["B"][k0 - 2:k0 + 3]]
    dst = [int(r) for r in g["cols"]["C"][k0 - 2:k0 + 3]]
    reg = np.concatenate([eng.residue_atoms(r) for r in dst])
    eng.x[reg] += np.random.default_rng(5).normal(scale=0.8, size=(len(reg), 3))
    start = eng.x.copy()
    xs, res, note = mn.propagate(eng, src, ["C"])
    assert set(res) >= set(dst) and note["targets"][0]["fit_rmsd_a"] < 0.01
    assert np.sqrt(((xs[reg] - truth[reg]) ** 2).sum(1).mean()) < 0.01
    out = mn.handle(eng, "ncs_apply", {"residues": src, "targets": ["C"]})
    assert out["live"] and set(dst) <= set(out["residues"])
    settle(eng)
    eng.accept()
    assert np.sqrt(((eng.x[reg] - truth[reg]) ** 2).sum(1).mean()) < 0.4
    assert len(eng.history) == 1
    eng.undo()
    assert np.array_equal(eng.x, start)
    eng.x = truth.copy()
    p = mn.payload(eng, refresh=True)["ncs"]["groups"][0]["ops"]["B>C"]
    # the page's operator on voxels: x_vox' = R x_vox + t maps copy B's voxels onto C's
    xb = (truth[eng.residue_atoms(src[0])] - eng.origin) / eng.apix
    xc = (truth[eng.residue_atoms(dst[0])] - eng.origin) / eng.apix
    assert np.allclose(xb @ np.reshape(p["R"], (3, 3)).T + p["t"], xc, atol=0.02)


def _node(body, data):
    src = f"const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" \
          f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));"
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(data), capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_clashes_and_secondary_match_the_worker(case):
    """The page's "too close" pairs (modelgeom.js environment, residue by residue) are modelgeom.heavy_contacts' pairs
    between residues (the quick heavy-atom rule with Probe's radii: not MolProbity's clash list, which needs hydrogens); its secondary structure is modelrestr.secondary's; H-bonds found are donor-acceptor N / O pairs 2.5-3.5 A."""
    m, _v, _o = case
    g = np.random.default_rng(2)
    y = replace(m, xyz=m.xyz + g.normal(scale=0.35, size=m.xyz.shape))       # clashes to find
    t = mv.trace_dict(y, 1.0, [0.0, 0.0, 0.0], "")
    t["xyz"] = (y.xyz).reshape(-1).tolist()                                   # unrounded
    t["name"] = y.name.astype(str).tolist()
    rr = mg.residues(y)
    want = {tuple(sorted((int(a), int(b)))) for a, b, _ in mg.heavy_contacts(y, rr)["pairs"] if rr["atom_res"][int(a)] != rr["atom_res"][int(b)]}
    got = _node("""const T = Object.assign({}, D); const by = G.atomsByResidue(T), out = [], hb = [];
        for (let r = 0; r < T.residues.key.length; r++) { const at = []; for (let k = by.start[r]; k < by.start[r + 1]; k++) at.push(by.order[k]);
          const E = G.environment(T, at); for (const c of E.clashes) out.push([Math.min(c.a, c.b), Math.max(c.a, c.b)]); for (const h of E.hbonds) hb.push([h.a, h.b, h.d]); }
        return {clashes: out, hbonds: hb, ss: Array.from(G.secondary(T))};""", t)
    assert want and {tuple(p) for p in got["clashes"]} == want
    el = y.element.astype(str)
    for a, b, d in got["hbonds"]:
        assert {el[a], el[b]} <= {"N", "O"} and 2.5 <= d <= 3.5
    ss_py = mrr.secondary(m.xyz, m)
    t0 = mv.trace_dict(m, 1.0, [0.0, 0.0, 0.0], "")
    t0["xyz"] = m.xyz.reshape(-1).tolist()
    ss_js = _node("return Array.from(G.secondary(D));", t0)
    assert list(map(int, ss_py)) == ss_js and (np.asarray(ss_js) > 0).any()


def test_the_editor_uses_the_jobs_ramachandran_weight(case, tmp_path):
    """An editor opened on a RefineModel job refines its zones with the job's rama_weight (the job's default, or the
    value the job was made with), not the energy's own 4 - as it does the job's cdl, b_max and sigma factor - and a copy
    for Fix all and the rotamer scoring's energy have it too."""
    from celeris import fixall, modeltools
    from celeris import modelrefine as mr
    from celeris.project import Project
    m, v, o = case
    p = Project(str(tmp_path / "prj"))
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    rj = _map_job(p, v)
    mv.write_cif(p.abs("start.cif"), y)
    j = jobs.new_job(p, "RefineModel", {"map": rj.id}, dict(model="start.cif", rotamers=False, adp=False, rama_weight=2.0,
                                                            peptide_flips=False, build_side_chains=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    for want in (2.0, mr.RefineModelSettings().rama_weight):
        j = p.job(j.id)
        eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
        z = eng.select([int(eng.nres // 2)], None, 10.0)
        assert eng.sub(z).E.w["rama"] == want
        assert fixall.make_copy(eng, device="cpu").sub(z).E.w["rama"] == want
        assert modeltools._scoring_energy(eng).w["rama"] == want
        if want == 2.0:                                            # the saved edits' job reopens with the parent's weight
            assert mz._handle(p, j, eng, "delete_residues", {"residues": [int(eng.nres - 1)]})["edits"] == 1
            assert mz.save_as_job(p, j, eng, "edited").params["rama_weight"] == 2.0
        p.set_params(j, _remove=("rama_weight",), model="start.cif")   # (no setting: the default)
        assert "rama_weight" not in p.job(j.id).params
    assert engine(case).sub(z).E.w["rama"] == mr.WEIGHTS["rama"]   # an engine of no job: the energy's own
