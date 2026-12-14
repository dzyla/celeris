# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoHandPick (tomohandpick.py) on a simulated tilt series reconstructed with a z offset (CPU-capable): models put,
fitted, checked and kept in the state file, sampled into picks on confirm (spheres at TomoPick's density, directions
as pose priors, objects kept in one half set, samples outside the tomogram kept and counted), refusals, reopen while no job
used it, and the audit trail."""
import json
import os

import numpy as np
import pytest

from celeris import audit, tomojobs
from celeris import tomo_pick as tk
from celeris import tomohandpick as th
from celeris.project import Project
from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume

from test_tomo_pick_extract import APIX, PSI, TILTS, ball, write_relion_series

Z0 = 50.0                       # the TomoReconstruct's z offset (Å)
THICK = 600.0


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("handpick")
    rng = np.random.default_rng(5)
    shape = (40, 112, 128)
    vol = np.zeros(shape, np.float32)
    for c in ([40, 40, 20], [90, 70, 20]):
        ball(vol, np.array(c, float), 3.0, 1.0)
    A = tilt_matrices(np.zeros(len(TILTS)), TILTS, np.full(len(TILTS), PSI))
    shifts = rng.normal(0, 10, (len(TILTS), 2))
    ims = -project_volume(vol, APIX, A, shifts, (144, 160))
    ims += rng.normal(0, 0.2 * ims.std(), ims.shape).astype(np.float32)
    star = write_relion_series(str(tmp / "rel"), "TS_v", ims, TILTS, shifts, 25000.0, APIX, (128, 112, 40))
    P = Project(str(tmp / "proj"))
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=star))
    j2 = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=j1.id), dict(apix=APIX, thickness_a=THICK, halves=False,
                                                                         size_a=(1280.0, 1120.0), z_offset_a=Z0))
    reg["TomoReconstruct"].run(P, j2)
    return P, j1, j2

def whole_or_cut(subset, obj, summ):
    """Every object in one half set - unless the job cut one because whole objects could not balance its halves
    (summary objects_cut_for_halves): then the halves are within 2 : 1 and an object lies in both."""
    subset, obj = np.asarray(subset), np.asarray(obj)
    split = sum(len(np.unique(subset[obj == k])) > 1 for k in np.unique(obj))
    cuts = summ.get("objects_cut_for_halves") or []
    if not cuts:
        return split == 0
    n = [int((subset == h).sum()) for h in (1, 2)]
    return split >= 1 and min(n) >= 0.5 * max(n) - 1



def rim_points(c, r, n):
    """n points on a sphere (not in one plane)."""
    d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 1], [-1, 1, -1]], float)
    d = d[:n] / np.linalg.norm(d[:n], axis=1, keepdims=True)
    return (np.asarray(c, float) + r * d).tolist()


PATH = [[-500.0, -300.0, 0.0], [-300.0, -250.0, 30.0], [-100.0, -300.0, 20.0], [100.0, -350.0, 0.0]]


def _Ms_Mp_z(sub, part):
    return np.einsum("nij,njk,k->ni", tk.matrices(sub), tk.matrices(part), [0.0, 0.0, 1.0])


def test_models_to_picks(project):
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    assert P.job(j.id).status == "waiting"
    pt = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], dir=[[0, 0, 100]]))
    assert pt["id"] >= 1 and len(pt["samples"]["X"]) == 1
    sp = th.put_model(P, j, dict(kind="sphere", ts="TS_v", clicks=rim_points([300, 150, Z0], 200, 6)))
    assert sp["params"]["radius"] == pytest.approx(200, abs=0.01)
    fl = th.put_model(P, j, dict(kind="filament", ts="TS_v", clicks=PATH, inplane="helical", twist_deg=20))
    assert len({pt["id"], sp["id"], fl["id"]}) == 3
    st = th.state(P, j)
    assert [m["id"] for m in st["models"]] == [pt["id"], sp["id"], fl["id"]]
    assert all(m["n_samples"] > 0 for m in st["models"])
    s = th.confirm(P, j)
    assert P.job(j.id).status == "finished"
    t = tk.load_picks(P, j, keep_only=False)[0]
    assert set(th.EXTRA) <= set(t) and s["models"] == {"point": 1, "sphere": 1, "filament": 1}
    assert s["picks"] == len(t["x_a"]) == int(np.sum(t["keep"]))
    kind = np.asarray(t["model_kind"])
    sph = kind == th.KINDS["sphere"]
    assert sph.sum() == tk.n_on_sphere(200, 60)                          # = TomoPick spheres' density
    r = np.linalg.norm(np.c_[t["x_a"], t["y_a"], t["z_a"]][sph] - [300, 150, Z0], axis=1)
    assert np.allclose(r, 200, atol=0.05)
    # the point's direction: (Ms Mp) e_z = (0, 0, 1); priors tilt 90 psi 0 on every row
    sub = np.c_[t["sub_rot"], t["sub_tilt"], t["sub_psi"]]
    part = np.c_[t["rot"], t["tilt"], t["psi"]]
    p = kind == th.KINDS["point"]
    assert np.allclose(_Ms_Mp_z(sub[p], part[p]), [[0, 0, 1]], atol=1e-4)
    assert np.allclose(t["tilt_prior"], 90) and np.allclose(t["psi_prior"], 0)
    assert np.allclose(part, [0, 90, 0])
    # sphere rows: z along the outward normal
    Xs = np.c_[t["x_a"], t["y_a"], t["z_a"]][sph]
    nrm = (Xs - [300, 150, Z0]) / 200.0
    assert np.allclose(_Ms_Mp_z(sub[sph], part[sph]), nrm, atol=1e-3)
    # filament rows: helical in-plane steps of 20 deg in a rotation-minimising frame
    f = kind == th.KINDS["filament"]
    assert f.sum() >= 5 and np.all(np.asarray(t["review"]) == 1)
    assert set(np.unique(t["subset"])) == {1, 2}
    assert whole_or_cut(t["subset"], t["model"], s) and s.get("objects_cut_for_halves")     # (the sphere: most picks)
    assert np.array_equal(np.asarray(t["sphere"])[~p], np.asarray(t["model"])[~p])      # the object id
    assert np.all(np.asarray(t["sphere"])[p] == -1)                              # (points: no object)
    assert len(np.unique(t["uid"])) == len(t["uid"])
    assert os.path.exists(os.path.join(j.path, "relion", "particles.star"))


def test_sample_model_matches_tomopick_spheres(project):
    P, _, j2 = project
    info = th.tomo_info(P, j2)["TS_v"]
    m = dict(id=1, kind="sphere", ts="TS_v", params=dict(centre=[0.0, 0.0, Z0], radius=150.0), spacing_a=60.0,
             inplane="random")
    out = th.sample_model(m, info, seed=3)
    rng = np.random.default_rng([3, 1])
    X, sub = tk.sphere_poses([0.0, 0.0, Z0], 150.0, 60.0, rng)
    assert np.allclose(out["X"], X) and np.allclose(out["angles"], sub, atol=1e-4) and out["outside"] == 0
    assert np.allclose(out["prior"], [90, 0])


def test_samples_outside_volume_kept(project):
    P, _, j2 = project
    info = th.tomo_info(P, j2)["TS_v"]
    top = info["origin_a"][2] + (info["shape"][0] - 0.5) * info["apix"]
    assert top == pytest.approx(Z0 + THICK / 2, abs=APIX)
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    th.put_model(P, j, dict(kind="sphere", ts="TS_v", clicks=rim_points([0, 0, top - 20], 100, 6)))
    s = th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    n = tk.n_on_sphere(100, 60)
    assert s["outside"] > 0 and len(t["z_a"]) == n and s["picks"] == n         # (kept, as annotations mode keeps them)
    assert int(np.sum(np.asarray(t["z_a"]) > top)) == s["outside"]               # (counted: those beyond the top)
    st = th.state(P, j)
    assert st["models"][0]["n_samples"] == n and st["models"][0]["outside"] == s["outside"]


def test_outside_counted_after_min_distance(project):
    """The outside count is of the samples written: one an earlier model's sample removes (min_distance_a) is not
    counted, so the summary's number equals the written picks beyond the tomogram."""
    P, _, j2 = project
    info = th.tomo_info(P, j2)["TS_v"]
    top = info["origin_a"][2] + (info["shape"][0] - 0.5) * info["apix"]
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0, min_distance_a=30.0))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, top + 40]]))             # outside, written
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[5, 0, top + 40], [300, 0, top + 40]]))   # first dropped
    s = th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    assert s["too_close"] == 1 and s["picks"] == 2
    assert s["outside"] == int(np.sum(np.asarray(t["z_a"]) > top)) == 2


def test_job_helical_inplane_only_for_filaments(project):
    """A job with in-plane "helical" (spec: filaments) still takes points, spheres, ellipsoids and the points added in
    review: those kinds fall back to random, as the spheres of a spheres candidates job do; a filament keeps helical,
    and a non-filament asking for helical itself is refused."""
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0, inplane="helical"))
    pt = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], dir=[[0, 0, 100]]))
    sp = th.put_model(P, j, dict(kind="sphere", ts="TS_v", clicks=rim_points([300, 150, Z0], 200, 6)))
    el = th.put_model(P, j, dict(kind="ellipsoid", ts="TS_v",
                                 clicks=[[300, 0, Z0], [-300, 0, Z0], [0, 200, Z0], [0, -200, Z0], [0, 0, Z0 + 150],
                                         [0, 0, Z0 - 150]]))
    fl = th.put_model(P, j, dict(kind="filament", ts="TS_v", clicks=PATH))
    assert [m["inplane"] for m in (pt, sp, el, fl)] == ["random", "random", "random", "helical"]
    ad = th.set_edit(P, j, "TS_v", dict(add=[[100, 100, 0]]))["added"]
    assert len(ad) == 1 and ad[0]["inplane"] == "random"
    with pytest.raises(ValueError, match="helical"):
        th.put_model(P, j, dict(kind="sphere", ts="TS_v", clicks=rim_points([0, 0, Z0], 150, 6), inplane="helical"))


def test_validation_kind_follows_the_candidates():
    """A TomoHandPick's half-set record names its candidates job's kind: a review of template-matched picks is
    "template", of a RELION particles.star "import"; clicked models alone (or blob / spheres candidates) "none"."""
    from types import SimpleNamespace as N
    from celeris import validation as vl
    jobs = {1: N(id=1, name="001_tomopick", type="TomoPick", params=dict(mode="template")),
            2: N(id=2, name="002_tomopick", type="TomoPick", params=dict(mode="star")),
            3: N(id=3, name="003_tomopick", type="TomoPick", params=dict(mode="spheres")),
            4: N(id=4, name="004_hand", type="TomoHandPick", params=dict(candidates=1)),
            5: N(id=5, name="005_hand", type="TomoHandPick", params=dict(candidates=2)),
            6: N(id=6, name="006_hand", type="TomoHandPick", params=dict(candidates=3)),
            7: N(id=7, name="007_hand", type="TomoHandPick", params=dict(candidates=None)),
            8: N(id=8, name="008_hand", type="TomoHandPick", params=dict(candidates=4))}
    prj = N(job=lambda j: jobs[j if isinstance(j, int) else j.id])
    assert [vl.parent_of(prj, i)[0] for i in range(4, 9)] == ["template", "import", "none", "none", "template"]
    assert vl.parent_of(prj, 7)[2] == "007_hand" and vl.parent_of(prj, 4)[2] == "001_tomopick"


def test_bad_model_leaves_state(project):
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[10, 10, 10]]))
    state_file = j.out("handpick.json")
    before = open(state_file, encoding="utf-8").read()
    with pytest.raises(ValueError, match="at least 4"):
        th.put_model(P, j, dict(kind="sphere", ts="TS_v", clicks=[[0, 0, 0]] * 2))
    with pytest.raises(ValueError, match="series"):
        th.put_model(P, j, dict(kind="point", ts="TS_none", clicks=[[0, 0, 0]]))
    with pytest.raises(ValueError, match="kind"):
        th.put_model(P, j, dict(kind="crown", ts="TS_v", clicks=[[0, 0, 0]]))
    assert open(state_file, encoding="utf-8").read() == before
    # edit (same id) and delete
    st = th.state(P, j)
    mid = st["models"][0]["id"]
    m = th.put_model(P, j, dict(id=mid, kind="point", ts="TS_v", clicks=[[20, 10, 10]]))
    assert m["id"] == mid and [x["clicks"] for x in th.state(P, j)["models"]] == [[[20.0, 10.0, 10.0]]]
    st = th.delete_model(P, j, mid)
    assert st["models"] == []
    with pytest.raises(ValueError, match="no model"):
        th.delete_model(P, j, mid)


def test_min_distance_drops_later_models_samples(project):
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0, min_distance_a=30.0))
    a = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0], [200, 0, 0]]))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[10, 0, 0], [400, 0, 0]]))
    r = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[-300, 0, 0]], rejected=True))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[-310, 0, 0]]))    # (a rejected model is in no one's way)
    s = th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    rej = np.asarray(t["model"]) == r["id"]
    assert rej.sum() == 1 and not t["keep"][rej][0] and t["review"][rej][0] == -1
    assert s["models"] == {"point": 3} and s["picks"] == 4
    t = {k: np.asarray(v)[~rej] for k, v in t.items()}
    X = np.c_[t["x_a"], t["y_a"], t["z_a"]]
    assert len(X) == 4 and not np.any(np.all(np.isclose(X, [10, 0, 0]), axis=1))
    assert (np.asarray(t["model"]) == a["id"]).sum() == 2
    assert np.allclose(np.c_[t["sub_rot"], t["sub_tilt"], t["sub_psi"], t["tilt_prior"]], 0)   # no direction: no pose


def test_points_are_objects_of_their_own(project):
    """Spec D8: each point of a point model is its own half-set object, joined to others only by the diameter."""
    P, _, j2 = project
    for clicks, split in (([[0, 0, 0], [400, 300, 0]], True),          # 500 A apart: two objects, one per half
                          ([[-400, 0, 0], [-350, 0, 0]], False)):      # 50 A apart (< diameter 80): one group
        j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
        m = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=clicks))
        th.confirm(P, j)
        t = tk.load_picks(P, j, keep_only=False)[0]
        assert len(t["subset"]) == 2 and (t["subset"][0] != t["subset"][1]) == split
        assert np.all(np.asarray(t["model"]) == m["id"])
        # no object id for points: read as one object, the two points in different half sets were reported by a
        # refinement as an object lying in both half sets (a warning that the FSC is inflated)
        assert np.all(np.asarray(t["sphere"]) == -1)
        from celeris.tomo_refine import objects_in_both_halves
        assert objects_in_both_halves(np.zeros(2, np.int64), np.asarray(t["sphere"], np.int64),
                                      np.asarray(t["subset"]))[1] == 0


def test_confirm_reopen_and_refusals(project):
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings())
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], dir=[[0, 0, 100]]))
    with pytest.raises(ValueError, match="diameter"):
        th.confirm(P, j)
    assert P.job(j.id).status == "waiting" and not P.job(j.id).params.get("confirmed")
    e = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    with pytest.raises(ValueError, match="nothing to write"):
        th.confirm(P, e)
    assert P.job(e.id).status == "waiting"
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0], [300, 200, 0]], dir=[[0, 0, 100], None]))
    s = th.confirm(P, j)
    assert s["picks"] == 2
    with pytest.raises(ValueError, match="finished"):
        th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[100, 0, 0]]))
    r = th.reopen(P, j)
    assert r.status == "waiting" and len(th.state(P, j)["models"]) == 1
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[100, 0, 0]]))
    assert th.confirm(P, j)["picks"] == 3
    from celeris import tomo_extract as te
    x = te.tomo_extract_job(P, j.id, None, te.TomoExtractSettings(bin=2.0, box=20, crop=16, max_dose=60.0,
                                                                  premultiply_ctf=False, invert=False,
                                                                  circle_crop=False, dtype="float32"))
    tomojobs.tomo_registry()["TomoExtract"].run(P, x)
    assert P.summary_of(x)["particles"] == 3
    with pytest.raises(ValueError, match=x.name):
        th.reopen(P, j)
    acts = [a["action"] for a in audit.entries(P, job=j.id)]
    assert acts.count("picks.tomo_review_confirmed") == 2 and acts.count("picks.tomo_review_reopened") == 1


def test_candidates_kept_and_rejected(project):
    P, _, j2 = project
    reg = tomojobs.tomo_registry()
    pk = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=60.0, ctf=False))
    reg["TomoPick"].run(P, pk)
    c = tk.load_picks(P, pk, keep_only=False)[0]
    keep0 = np.asarray(c["keep"], bool)
    assert keep0.any() and (~keep0).any()
    off, on = str(int(c["uid"][np.flatnonzero(keep0)[0]])), str(int(c["uid"][np.flatnonzero(~keep0)[0]]))
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    assert P.job(j.id).status == "waiting" and P.job(j.id).inputs == [j2.id, pk.id]
    with th._lock(j):
        st = th.load_state(j)
        st["series"]["TS_v"] = dict(th=None, off=[off], on=[on], seen=True)
        th._save_state(j, st)
    th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], dir=[[0, 0, 100]]))
    s = th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    cand = np.asarray(t["model_kind"]) == th.KINDS["candidate"]
    assert cand.sum() == len(c["uid"]) and np.array_equal(np.sort(t["uid"][cand]), np.sort(c["uid"]))
    uid = np.asarray(t["uid"]).astype(str)
    r = dict(zip(uid, zip(np.asarray(t["keep"], bool), np.asarray(t["review"]))))
    assert r[off] == (False, -1) and r[on] == (True, 1)
    assert np.all(np.asarray(t["model"])[cand] == -1)
    assert s["candidates_kept"] == int(keep0.sum()) and s["candidates_rejected"] == 1
    assert s["picks"] == int(keep0.sum()) + 1
    from celeris import jobs                        # made as the form and the API make it: candidates kept as given
    k = jobs.new_job(P, "TomoHandPick", dict(tomograms=j2.id, candidates=pk.id), dict(diameter_a=60.0))
    assert P.job(k.id).params["candidates"] == pk.id and P.job(k.id).status == "waiting"


def test_registered(project):
    from celeris import citations, lanes, mdpage, scheduler, uimeta, wiki
    reg = tomojobs.tomo_registry()
    assert "TomoHandPick" in reg and "TomoHandPick" in tomojobs.TOMO_JOB_TYPES
    assert reg["TomoHandPick"].holds == ("picks",)
    assert "TomoHandPick" in scheduler.LIGHT_JOBS and "TomoHandPick" in scheduler.CPU_JOBS
    assert "TomoHandPick" in lanes.LOCAL_ONLY
    assert "TomoHandPick" in dict(uimeta.GROUPS)["Tomography"] and uimeta.TYPES["TomoHandPick"]["name"]
    assert "TomoHandPick" in citations.JOB_REFS and "TomoHandPick" in mdpage.GUIDE_FOR
    assert wiki.WIKI_FOR["TomoHandPick"] == "tomohandpick"
    # made through the registry (as the form and the API make it)
    P, _, j2 = project
    j = tomojobs.new_job(P, "TomoHandPick", dict(tomograms=j2.id), dict(diameter_a=100.0))
    assert P.job(j.id).status == "waiting" and P.job(j.id).params["tomograms"] == j2.id
    json.dumps(th.state(P, j))


# ------------------------------------------------------------------------------------------- reviewing candidates
def _blob_pick(P, j2):
    """A blob TomoPick on the module's tomogram (its candidates, scores and the input's own keep)."""
    pk = tomojobs.new_job(P, "TomoPick", dict(tomograms=j2.id), dict(mode="blob", diameter_a=60.0, ctf=False))
    tomojobs.tomo_registry()["TomoPick"].run(P, pk)
    return pk, tk.load_picks(P, pk, keep_only=False)[0]


def test_review_candidates(project):
    P, _, j2 = project
    pk, c = _blob_pick(P, j2)
    n = len(c["uid"])
    assert n >= 8
    order = np.argsort(-np.asarray(c["score"], np.float64))
    th6 = float(c["score"][order[5]])                                 # the 6th best: 6 kept
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    th.set_threshold(P, j, th6, ts="TS_v")
    cd = th.candidates(P, j, "TS_v")
    assert len(cd["uid"]) == n and all(isinstance(u, str) for u in cd["uid"])
    assert sum(1 for x in cd["state"] if x == 1) == 6 and len(cd["X"]) == n and len(cd["axis"]) == n
    assert np.array_equal(np.asarray(cd["keep0"], bool), np.asarray(c["keep"], bool))
    off, on = str(int(c["uid"][order[0]])), str(int(c["uid"][order[6]]))
    out = th.set_edit(P, j, "TS_v", dict(off=[off], on=[on], add=[[0.0, 0.0, Z0]], seen=True))
    assert out["edits"]["off"] == [off] and out["edits"]["on"] == [on] and out["edits"]["seen"]
    assert len(out["added"]) == 1 and out["added"][0]["kind"] == "point"
    st = dict(zip(out["candidates"]["uid"], out["candidates"]["state"]))
    assert st[off] == -1 and st[on] == 1 and sum(1 for x in st.values() if x == 1) == 6
    s = th.confirm(P, j)
    t = tk.load_picks(P, j, keep_only=False)[0]
    keep, kind, rev = np.asarray(t["keep"], bool), np.asarray(t["model_kind"]), np.asarray(t["review"])
    cand = kind == th.KINDS["candidate"]
    assert (keep & cand).sum() == 6 - 1 + 1 and (keep & (kind == th.KINDS["point"])).sum() == 1
    assert s["picks"] == 7 == keep.sum()
    uid = np.asarray(t["uid"]).astype(str)
    i = int(np.flatnonzero(uid == off)[0])
    assert not keep[i] and rev[i] == -1 and rev[uid == on][0] == 1
    assert np.all(rev[keep & cand & (uid != on)] == 0)
    # kept candidates keep their input uid and pose columns
    src = {str(int(u)): k for k, u in enumerate(c["uid"])}
    for k in np.flatnonzero(keep & cand):
        r = src[uid[k]]
        for col in ("x_a", "y_a", "z_a", "score", "sub_rot", "sub_tilt", "sub_psi", "rot", "tilt", "psi"):
            assert t[col][k] == pytest.approx(c[col][r]), col


def _spheres_pick(P, j2, centres, radii, keep, spacing=60.0):
    """A spheres TomoPick written as its run writes one (spheres table + the particles of the kept spheres)."""
    from celeris.tomo_io import TiltSeriesSet
    pk = P.new_job("TomoPick", dict(tk.TomoPickSettings(mode="spheres", spacing_a=spacing).__dict__, tomograms=j2.id),
                   [P.job(j2.id)], "sph")
    C, R, K = np.asarray(centres, float), np.asarray(radii, float), np.asarray(keep, bool)
    sp = {0: dict(x_a=C[:, 0], y_a=C[:, 1], z_a=C[:, 2], radius_a=R, score=np.linspace(2.0, 1.0, len(R)), keep=K)}
    cols = tk.spheres_to_particles("TS_v", C[K], R[K], spacing, 0, 0)
    tk.save_picks(P, pk, TiltSeriesSet.load(P, j2.id), {0: cols}, sp)
    P.set_status(pk, "finished", dict(picks=int(len(cols["x_a"]))))
    return pk


def test_spheres_input_becomes_sphere_models(project):
    P, _, j2 = project
    centres = [[-300.0, -200.0, Z0], [300.0, 200.0, Z0], [0.0, 250.0, Z0]]
    pk = _spheres_pick(P, j2, centres, [150.0, 120.0, 100.0], [True, True, False])
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    ms = th.state(P, j)["models"]
    assert [m["kind"] for m in ms] == ["sphere"] * 3
    assert [m["source"]["sphere"] for m in ms] == [0, 1, 2] and all(m["source"]["job"] == pk.name for m in ms)
    assert [m["params"]["radius"] for m in ms] == [150.0, 120.0, 100.0]
    cd = th.candidates(P, j, "TS_v")
    assert cd["uid"] == [] and [m["id"] for m in cd["spheres"]] == [m["id"] for m in ms]
    assert [m["keep"] for m in cd["spheres"]] == [True, True, False]
    assert len(th.state(P, j)["models"]) == 3                       # (made once)
    # the second one rejected (as the page saves it: no clicks, its centre and radius kept)
    m1 = dict(ms[1], rejected=True)
    m1.pop("params")
    th.put_model(P, j, m1)
    s = th.confirm(P, j)
    t = tk.load_picks(P, j)[0]                                      # kept picks only
    mid = np.asarray(t["model"])
    assert set(np.unique(mid)) == {ms[0]["id"]} and s["models"] == {"sphere": 1}
    assert len(mid) == tk.n_on_sphere(150.0, 60.0)
    r = np.linalg.norm(np.c_[t["x_a"], t["y_a"], t["z_a"]] - centres[0], axis=1)
    assert np.allclose(r, 150.0, atol=0.05)
    # one vesicle's particles in ONE half set, and both halves used when there are two vesicles
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    th.set_threshold(P, j, 0.0)                                     # every sphere kept, the third too
    th.confirm(P, j)
    t = tk.load_picks(P, j)[0]
    mid, sub = np.asarray(t["model"]), np.asarray(t["subset"])
    assert len(np.unique(mid)) == 3
    for m in np.unique(mid):
        assert len(np.unique(sub[mid == m])) == 1
    assert set(np.unique(sub)) == {1, 2}


@pytest.fixture
def client(project, tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    return TestClient(create(str(tmp_path / "web"), project_dir=project[0].root))


def test_edits_survive_rethreshold_and_uids_are_strings(project, client):
    from celeris.tomo_io import TiltSeriesSet
    P, _, j2 = project
    pk, c = _blob_pick(P, j2)
    uids = [str(int(u)) for u in c["uid"]]
    assert any(int(u) > 2 ** 53 for u in uids)
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    s = client.get("/api/project/tomo/handpick/series", params=dict(job=j.name, ts="TS_v")).json()
    cu = s["candidates"]["uid"]
    assert all(isinstance(u, str) for u in cu) and sorted(cu) == sorted(uids)
    assert {int(u) for u in cu} == {int(u) for u in c["uid"]}
    off = [uids[0], uids[1]]
    on = [uids[2]]
    r = client.post("/api/project/tomo/handpick/edit", json=dict(job=j.name, ts="TS_v", edit=dict(off=off, on=on)))
    assert r.status_code == 200, r.text
    # the input written again: rows shuffled, new keep flags, the second rejected candidate removed
    rng = np.random.default_rng(1)
    k = np.flatnonzero(np.asarray(c["uid"]).astype(str) != uids[1])
    k = k[rng.permutation(len(k))]
    c2 = {key: np.asarray(v)[k] for key, v in c.items()}
    c2["keep"] = rng.random(len(k)) < 0.5
    tk.save_picks(P, pk, TiltSeriesSet.load(P, j2.id), {0: c2})
    cd = th.candidates(P, j, "TS_v")
    st = dict(zip(cd["uid"], cd["state"]))
    assert uids[1] not in st and st[uids[0]] == -1 and st[uids[2]] == 1
    k0 = dict(zip(cd["uid"], cd["keep0"]))
    for u, kk in zip(np.asarray(c2["uid"]).astype(str), c2["keep"]):
        assert k0[u] == bool(kk) and (st[u] == (1 if kk else 0) or u in off + on)
    assert th.state(P, j)["series"]["TS_v"]["missing"] == 1
    assert client.get("/api/project/tomo/handpick/state", params=dict(job=j.name)).json()["series"][0]["missing"] == 1


def test_threshold_per_series_and_all(project):
    P, _, j2 = project
    pk, c = _blob_pick(P, j2)
    sc = np.sort(np.asarray(c["score"], np.float64))[::-1]
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=60.0), candidates=pk.id)
    kept = lambda: sum(1 for x in th.candidates(P, j, "TS_v")["state"] if x == 1)      # noqa: E731
    assert kept() == int(np.sum(c["keep"]))                            # no threshold: the input's own keep
    th.set_threshold(P, j, float(sc[2]))                               # every tomogram
    assert kept() == 3 and th.load_state(j)["threshold"] == float(sc[2])
    th.set_threshold(P, j, float(sc[4]), ts="TS_v")                    # this tomogram's overrides it
    assert kept() == 5
    th.set_threshold(P, j, float(sc[0]))                               # the global moved: TS_v keeps its own
    assert kept() == 5 and th.load_state(j)["series"]["TS_v"]["th"] == float(sc[4])
    th.set_threshold(P, j, float(sc[1]), clear=True)                   # Apply to all: the series' own cleared
    assert kept() == 2 and th.load_state(j)["series"]["TS_v"]["th"] is None
    th.set_threshold(P, j, float(sc[4]), ts="TS_v")
    th.set_threshold(P, j, None, clear=True)                           # clear: both gone
    st = th.load_state(j)
    assert st["threshold"] is None and st["series"]["TS_v"]["th"] is None
    assert kept() == int(np.sum(c["keep"]))
    # kept() on arrays: the hand decisions over the threshold
    cands = dict(uid=np.array([5, 6, 7, 8], np.int64), score=np.array([1.0, 2.0, 3.0, 4.0]),
                 keep=np.array([True, False, True, False]))
    keep, rev = th.kept(cands, 2.5, dict(off=["8"], on=["5"]))
    assert keep.tolist() == [True, False, True, False] and rev.tolist() == [1, 0, 0, -1]
    keep, rev = th.kept(cands, None, {})
    assert keep.tolist() == [True, False, True, False] and rev.tolist() == [0, 0, 0, 0]


def test_a_new_models_key_makes_it_once(project):
    """A new model's save sent twice (its first answer lost, or the page's last saves sent as it closed)
    carries the page's key: the second replaces the first instead of making a duplicate; a bad key is refused."""
    P, _, j2 = project
    j = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=80.0))
    a = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], key="pabc.1"))
    b = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0], [300, 0, 0]], key="pabc.1"))
    c = th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 300, 0]], key="pabc.2"))
    st = th.load_state(P.job(j.id))
    assert a["id"] == b["id"] != c["id"] and len(st["models"]) == 2
    assert [len(m["clicks"]) for m in st["models"]] == [2, 1] and st["models"][0]["key"] == "pabc.1"
    with pytest.raises(ValueError, match="key"):
        th.put_model(P, j, dict(kind="point", ts="TS_v", clicks=[[0, 0, 0]], key="a b/../c"))


def test_review_keeps_the_candidates_objects(project):
    """A hand-pick job that goes through another's picks keeps their objects: the segments of a filament drawn in the
    first job, 60 A apart with a diameter of 40 A, are one object in the second job's table too - one half set, one
    object id (apart from the second job's own model ids) - where every candidate its own object split them between
    the half sets."""
    P, _, j2 = project
    a = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=40.0, spacing_a=60.0))
    paths = ([[-400, -300, Z0], [0, -300, Z0], [400, -300, Z0]], [[-400, 300, Z0], [0, 300, Z0], [400, 300, Z0]])
    for cl in paths:
        th.put_model(P, a, dict(kind="filament", ts="TS_v", clicks=cl))
    th.confirm(P, a)
    ta = tk.load_picks(P, a, keep_only=False)[0]
    assert len(np.unique(ta["sphere"])) == 2 and len(ta["uid"]) >= 20
    b = th.handpick_job(P, j2.id, th.TomoHandPickSettings(diameter_a=40.0, spacing_a=60.0), candidates=a.id)
    m = th.put_model(P, b, dict(kind="point", ts="TS_v", clicks=[[0, 0, Z0]]))
    th.confirm(P, b)
    t = tk.load_picks(P, b, keep_only=False)[0]
    cand = np.asarray(t["model_kind"]) == th.KINDS["candidate"]
    assert cand.sum() == len(ta["uid"])
    obj_a = dict(zip(np.asarray(ta["uid"]).tolist(), np.asarray(ta["sphere"]).tolist()))
    was = np.array([obj_a[int(u)] for u in np.asarray(t["uid"])[cand]])
    now, sub = np.asarray(t["sphere"])[cand], np.asarray(t["subset"])[cand]
    assert np.array_equal(now, th.CANDIDATE_OBJ0 + was) and m["id"] not in now.tolist()
    for k in np.unique(was):                                   # each filament whole, the two in different halves
        assert len(np.unique(sub[was == k])) == 1
    assert set(sub.tolist()) == {1, 2}
    from celeris.tomo_refine import objects_in_both_halves
    assert objects_in_both_halves(np.zeros(len(now), np.int64), now.astype(np.int64), sub) == (2, 0)
