# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""SubtomoRefine (sta3d_job.py, "Subtomogram averaging (3D)"): rounds of alignment and averaging with a
gold standard, on a synthetic Dynamo project (tests/dynamo_sim.make_grid_project: 600 particles, SNR 0.3, a -54 / +66
degree missing wedge, the table's poses 10 degrees off the truth) imported and cropped as a user would. CPU.

The particle is test_sta3d's cluster of Gaussian blobs (24 voxels), whose small blobs pin the angles. dynamo_sim's
smoother particle() holds too little angular detail at SNR 0.3 for the 4 degree bound: aligned against the TRUE map
from the TRUE poses its median error is 2.95 deg (2.86 with a 1.25 deg step), against the job's own average 3.9 deg,
and the gold-standard refinement settles at 4.5-4.65 deg (map cc 0.994) whatever the rounds, oversampling or reference
weighting (task-7 report).

    CELERIS_DEVICE=cpu pytest -q tests/test_sta3d_job.py
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dynamo_sim import make_grid_project  # noqa: E402
from test_sta3d import blobs, render  # noqa: E402

from celeris import dynamo_io as dio  # noqa: E402
from celeris import jobs, tomojobs  # noqa: E402
from celeris import sta3d_job as sj  # noqa: E402
from celeris.maputil import read_mrc  # noqa: E402
from celeris.project import Project  # noqa: E402
from celeris.tomo_pick import PICK_COLUMNS, matrices, rotate  # noqa: E402
from celeris.voltools import window  # noqa: E402

BOX = 32
PARTICLE = 24                   # the particle's cube in the tomograms
# two short rounds (the test's budget): +-10 deg in steps of 10, then +-5 deg in steps of 5 with one finer level
ROUNDS = [dict(cone_range=20, cone_sampling=10, inplane_range=20, inplane_sampling=10, refine=0, iterations=1,
               shift_limit_px=2, shift_modus=2),
          dict(cone_range=10, cone_sampling=5, inplane_range=10, inplane_sampling=5, refine=1, refine_factor=1,
               iterations=2, shift_limit_px=2, shift_modus=2)]
HISTORY_KEYS = ("round", "iteration", "res", "fsc_band_mean", "moved", "step", "seconds", "at_bound", "recropped")
OFF_ROW, OFF_VOX = 0, 3          # this table row's x moved by 3 voxels: found off-centre, cut again (re-crop)


def _cc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _angle(A, B):
    tr = np.einsum("nji,nji->n", A, B)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _run(P, job_type, inputs, settings):
    j = jobs.new_job(P, job_type, inputs, settings)
    lines = []
    out = jobs.registry()[job_type].run(P, j, log=lines.append)
    return P.job(j.id), out, "\n".join(map(str, lines))


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("sta3d_job")
    truth = make_grid_project(str(d / "dyn"), n=600, snr=0.3, perturb_deg=10.0, seed=4,
                              ref=render(blobs(), box=PARTICLE))
    t = dio.read_tbl(truth["table"])                 # one particle's table position 3 voxels off its true centre
    t.loc[OFF_ROW, "x"] = t.loc[OFF_ROW, "x"] + OFF_VOX
    dio.write_tbl(t, truth["table"])
    truth["x_table"] = t["x"].to_numpy().copy()
    P = Project(str(d / "prj"))
    imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
    crop, out, _ = _run(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=BOX))
    assert out["particles"] == 600
    return truth, P, crop


@pytest.fixture(scope="module")
def refined(sim):
    truth, P, crop = sim
    j, out, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(ROUNDS)))
    return j, out, log


def test_refine_end_to_end(sim, refined):
    """From poses 10 deg off: the map is the phantom (cc > 0.95), the poses within 4 deg of the truth (median), one
    history entry per iteration with the per-round statistics, the half sets never share a particle, a Dynamo table
    per iteration."""
    truth, P, crop = sim
    j, out, log = refined
    assert j.status == "finished"
    ref = window(torch.as_tensor(truth["ref"]), BOX).numpy()
    m, apix = read_mrc(j.find("map_nomask.mrc"))
    assert m.shape == (BOX,) * 3 and apix == pytest.approx(truth["apix"], rel=1e-3)
    c = _cc(m, ref)
    poses = P.table(j, "poses").read()
    picks = P.table(j, "picks").read()
    M = matrices(np.stack([poses["rot"], poses["tilt"], poses["psi"]], 1))
    tag = np.asarray(picks["tag"]).astype(int) - 1                  # the table's tag: 1-based row of the truth
    err = _angle(truth["M"][tag], M)
    err0 = _angle(truth["M"][tag], truth["M_table"][tag])
    print(f"map cc {c:.4f}; angle error median {np.median(err):.2f} deg (start {np.median(err0):.2f}), "
          f"90 % {np.percentile(err, 90):.2f}; resolution {out.get('resolution_a')} A")
    assert c > 0.95
    assert np.median(err) < 4.0
    hist = out["history"]
    n_it = sum(r["iterations"] for r in ROUNDS)
    assert len(hist) == n_it
    for h in hist:
        assert all(k in h for k in HISTORY_KEYS), sorted(h)
    assert [h["round"] for h in hist] == [1, 2, 2]
    # gold standard: a uid in one half set only, both halves used
    half = np.asarray(poses["half"])
    uid = np.asarray(poses["uid"], np.int64)
    assert set(np.unique(half).tolist()) == {0, 1}
    for u in np.unique(uid):
        assert len(np.unique(half[uid == u])) == 1
    assert len(np.unique(uid)) == len(uid) == 600
    by_uid = dict(zip(uid.tolist(), half.tolist()))
    assert [by_uid[u] + 1 for u in np.asarray(picks["uid"], np.int64).tolist()] == np.asarray(picks["subset"]).tolist()
    # Dynamo tables: the start and one per iteration, the import's columns kept
    for it in range(n_it + 1):
        p = os.path.join(j.path, "dynamo", f"refined_table_ref_001_ite_{it:04d}.tbl")
        assert os.path.isfile(p), p
    t = dio.read_tbl(os.path.join(j.path, "dynamo", f"refined_table_ref_001_ite_{n_it:04d}.tbl"))
    assert len(t) == 600 and t.shape[1] >= 35
    o = np.argsort(t["tag"].to_numpy())
    Md = dio.dynamo_matrix(t["tdrot"].to_numpy()[o], t["tilt"].to_numpy()[o], t["narot"].to_numpy()[o])
    assert np.median(_angle(truth["M"], Md)) < 4.0
    assert np.allclose(t["x"].to_numpy()[o], truth["x_table"])                    # positions kept, shifts in dx
    for name in ("map.mrc", "half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc", "fsc.json", "fsc.png", "rounds.png"):
        assert j.find(name), name
    # imported poses (no half sets in the table: x halves of each tomogram): unknown, for that reason, and the start
    # averages' shared band is on the record
    rec = out["validation"]
    assert rec["status"] == "unknown", rec
    assert "import_no_halves" in {r["code"] for r in rec["reasons"]}
    assert "median x of each tomogram" in next(r["text"] for r in rec["reasons"] if r["code"] == "import_no_halves")
    assert any("half averages at the input poses" in s_["what"] for s_ in rec["shared"]), rec["shared"]
    # the re-crop: the particle placed 3 voxels off is cut again and ends at its true centre
    assert sum(h["recropped"] for h in hist) > 0
    k = int(np.flatnonzero(tag == OFF_ROW)[0])
    X = np.stack([picks["x_a"], picks["y_a"], picks["z_a"]], 1)
    d = np.linalg.norm(X[k] - truth["X"][OFF_ROW])
    print(f"re-cropped per iteration {[h['recropped'] for h in hist]}; the offset particle's centre {d:.2f} A from "
          f"the truth (start {OFF_VOX * truth['apix']:.1f} A)")
    assert d < 0.75 * truth["apix"]


def test_poses_feed_tomo_extract(sim, refined):
    """The refinement's picks (Ms = I, Mp = M, refined X) hold the refined poses; TomoExtract takes them only when the
    import linked the tomograms to a tilt-series set (here it did not: refused with the reason)."""
    truth, P, crop = sim
    j, out, _ = refined
    picks = P.table(j, "picks").read()
    assert set(PICK_COLUMNS) <= set(picks)
    assert np.allclose(picks["sub_rot"], 0) and np.allclose(picks["sub_tilt"], 0) and np.allclose(picks["sub_psi"], 0)
    tag = np.asarray(picks["tag"]).astype(int) - 1
    X = np.stack([picks["x_a"], picks["y_a"], picks["z_a"]], 1)
    assert np.abs(X - truth["X"][tag]).max() < 2.0 * truth["apix"]           # refined centres near the true ones
    # these tomograms belong to no tilt series (imported without `series`): TomoExtract refuses them, saying what to
    # do (tests/test_dynamo_bridge.py runs the linked route to TomoRefine3D)
    from celeris.tomo_extract import LINK_MESSAGE
    with pytest.raises(ValueError) as e:
        jobs.new_job(P, "TomoExtract", dict(picks=j.id), dict(box=32, crop=32))
    assert LINK_MESSAGE in str(e.value)
    # priors in the new frame (Ms = I): TomoRefine3D's tilt / psi of Mp at the refined pose equal them, so its prior
    # terms read 0 there
    from celeris.tomo_refine import _psi_deg, _tilt_deg, psi_log_prior, tilt_log_prior
    Mp = torch.as_tensor(matrices(np.stack([picks["rot"], picks["tilt"], picks["psi"]], 1)), dtype=torch.float32)
    dt = _tilt_deg(Mp) - torch.as_tensor(np.asarray(picks["tilt_prior"], np.float32))
    dp = _psi_deg(Mp) - torch.as_tensor(np.asarray(picks["psi_prior"], np.float32))
    dp = (dp + 180) % 360 - 180
    assert float(dt.abs().max()) < 0.05 and float(dp[(_tilt_deg(Mp) - 90).abs() < 80].abs().max()) < 0.05
    assert float(tilt_log_prior(dt, 5.0).abs().max()) < 1e-3
    assert float(psi_log_prior(dp[(_tilt_deg(Mp) - 90).abs() < 80], 5.0).abs().max()) < 1e-3


def test_symmetry_given_only(sim):
    """sym C4 puts the four operators into the average (the map equals its own 90 deg turn about z); C1 imposes
    nothing (the phantom has no symmetry: its turn differs). No symmetry is searched for or reported unless given."""
    truth, P, crop = sim
    one = [dict(cone_range=0, cone_sampling=1, inplane_range=0, inplane_sampling=1, refine=0, iterations=1,
                shift_limit_px=0, shift_modus=1)]
    c4, out4, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(one), sym="C4"))
    c1, out1, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(one), sym="C1"))
    assert out4["sym"] == "C4" and out1["sym"] == "C1"
    m4, _ = read_mrc(c4.find("map_nomask.mrc"))
    m1, _ = read_mrc(c1.find("map_nomask.mrc"))
    rz = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])     # 90 deg about z (voxel BOX // 2)
    r4 = _cc(m4, rotate(torch.as_tensor(m4), rz)[0].numpy())
    r1 = _cc(m1, rotate(torch.as_tensor(m1), rz)[0].numpy())
    print(f"cc with its 90 deg turn: C4 {r4:.4f}, C1 {r1:.4f}")
    assert r4 > 0.99 and r1 < 0.9
    assert not any("symmetry" in str(k) and "detect" in str(k) for k in out1)


def test_global_first_round_from_imported_poses_is_not_verified(sim, monkeypatch):
    """The default first round (360 / 360) from imported poses: each half started from its own average at poses aligned
    against one reference before the split, so the poses are not fresh (the split is made here: "no_halves"), the
    halves share that band and the record is unknown, not verified (this path once read "verified").
    The alignment is replaced by the identity (this test is about the record, not the search)."""
    from celeris import sta3d
    truth, P, crop = sim

    def same(sub, wedges, ref, mask, M0, t0, r, dev, apix=None, stats=None, **kw):
        n = len(M0)
        if stats is not None:
            stats.update(wrap_lo_px=[-2.0] * 3, wrap_hi_px=[2.0] * 3, at_bound=0, at_bound_mask=np.zeros(n, bool))
        return np.asarray(M0, np.float64), np.asarray(t0, np.float64), np.full(n, 0.5, np.float32)
    monkeypatch.setattr(sta3d, "align", same)
    glob = [dict(cone_range=360, cone_sampling=30, inplane_range=360, inplane_sampling=30, refine=0, iterations=1,
                 shift_limit_px=2, shift_modus=2)]
    j, out, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(glob)))
    rec = out["validation"]
    print(rec["status"], [r["code"] for r in rec["reasons"]], rec["shared"])
    assert rec["split"] == "no_halves"
    assert rec["status"] == "unknown", rec
    assert "import_no_halves" in {r["code"] for r in rec["reasons"]}
    assert any("half averages at the input poses" in s_["what"] for s_ in rec["shared"])
    assert {r["code"] for r in rec["reasons"]} & {"fsc_in_shared_band", "fsc_near_shared_band", "band_edge_disagrees",
                                                 "band_edge_missing"}
    # the number is marked where it is quoted: the summary, the job list's key and the run log's last line
    from celeris.sta3d_job import key
    from celeris.validation import NOT_A_TEST
    assert out["resolution_not_a_test"] == NOT_A_TEST
    assert "(not a test)" in key(out)
    assert NOT_A_TEST in log.strip().splitlines()[-1]


def test_fsc_guards():
    """mask_leak_guard fires on a tight curve far above the loose one before its crossing, not on a small gap;
    cut_after zeroes the weights past the reported crossing; separation works within a half set only."""
    from celeris.sta3d_job import cut_after, mask_leak_guard, separation_keep
    k = np.arange(33)
    loose = np.clip(1.2 - k / 12, 0, 1)
    assert mask_leak_guard(np.clip(loose + 0.1, 0, 1), loose) is None
    tight = np.where((k >= 8) & (k <= 14), np.minimum(loose + 0.45, 1), loose)
    tight[20:] = 0.05
    g = mask_leak_guard(tight, loose)
    assert g is not None and g["shells"][0] >= 8 and g["shells"][1] <= 14 and g["max_gap"] > 0.3
    f = cut_after(np.full(33, 0.5), 320.0, 320.0 / 10)
    assert float(f[10]) == 0.5 and float(f[11:].abs().max()) == 0
    X = np.array([[0.0, 0, 0], [5.0, 0, 0], [100.0, 0, 0]])
    tomo, cc = np.zeros(3, int), np.array([0.9, 0.8, 0.7])
    assert separation_keep(X, tomo, cc, 20.0).tolist() == [True, False, True]
    assert separation_keep(X, tomo, cc, 20.0, np.array([1, 2, 1])).tolist() == [True, True, True]


def test_fsc_guard_small_particle_pinned():
    """Current behaviour, pinned: ideal half maps (signal-to-noise x per shell in the tight mask, noise power
    proportional to the mask's volume, so F = x / (x + V)) - the guard fires when the loose mask holds 5 times the
    tight one's volume (gap up to (sqrt 5 - 1) / (sqrt 5 + 1) = 0.38, as about a small particle with the fixed
    19 + 15 A loose shell) and not at 2.5 times (0.22). Genuine data, not leakage: the loose number is then reported
    (conservative; documented in docs/guide-sta.md)."""
    from celeris.sta3d_job import mask_leak_guard
    x = np.r_[1e6, 50.0 * 0.7 ** np.arange(32)]               # shell 0, then falling SNR
    tight = x / (x + 1)
    g5 = mask_leak_guard(tight, x / (x + 5))
    assert g5 is not None and 0.35 < g5["max_gap"] < 0.39
    assert mask_leak_guard(tight, x / (x + 2.5)) is None


def test_continuation_of_a_gold_standard_run_is_verified(sim, monkeypatch):
    """The shared-band rule does not fire on every path: a run whose first round is global from a map file (no imported poses in its
    start) is verified, and a SubtomoRefine continuing it - its picks cut again, the half sets kept, each half from its
    own average - is verified too, with no start band of its own. The alignment is the identity (the record is under
    test, not the search). The file's low-pass (START_RES_A, 40 A) is set to 100 A here: the synthetic box (32 voxels
    of 10.8 A, Nyquist 21.6 A) cannot put a crossing the required 6 shells past a 40 A band."""
    from celeris import sta3d
    from celeris import sta3d_job as s3j
    from celeris.maputil import write_mrc
    truth, P, crop = sim
    monkeypatch.setattr(s3j, "START_RES_A", 100.0)

    def same(sub, wedges, ref, mask, M0, t0, r, dev, apix=None, stats=None, **kw):
        n = len(M0)
        if stats is not None:
            stats.update(wrap_lo_px=[-2.0] * 3, wrap_hi_px=[2.0] * 3, at_bound=0, at_bound_mask=np.zeros(n, bool))
        return np.asarray(M0, np.float64), np.asarray(t0, np.float64), np.full(n, 0.5, np.float32)
    monkeypatch.setattr(sta3d, "align", same)
    ref = os.path.join(P.root, "ref_truth.mrc")
    write_mrc(ref, window(torch.as_tensor(truth["ref"]), BOX).numpy(), truth["apix"])
    glob = [dict(cone_range=360, cone_sampling=30, inplane_range=360, inplane_sampling=30, refine=0, iterations=1,
                 shift_limit_px=2, shift_modus=2)]
    a, out_a, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(glob), reference_map=ref))
    rec_a = out_a["validation"]
    print("first:", rec_a["status"], rec_a["split"], [r["code"] for r in rec_a["reasons"]], rec_a["shared"])
    assert rec_a["status"] == "verified", rec_a
    assert not any("half averages at the input poses" in s_["what"] for s_ in rec_a["shared"])
    crop2, _, _ = _run(P, "TomoCropSubvolumes", dict(picks=a.id), dict(box_px=BOX))
    local = [dict(cone_range=10, cone_sampling=5, inplane_range=10, inplane_sampling=5, refine=0, iterations=1,
                  shift_limit_px=2, shift_modus=2)]
    c, out_c, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop2.id), dict(rounds=json.dumps(local)))
    rec_c = out_c["validation"]
    print("continued:", rec_c["status"], rec_c["split"], [r["code"] for r in rec_c["reasons"]], rec_c["shared"])
    assert out_c["half_sets"] == "kept" and rec_c["split"] == "kept"
    assert rec_c["status"] == "verified", rec_c
    assert not any("half averages at the input poses" in s_["what"] for s_ in rec_c["shared"])
    assert not out_c.get("resolution_not_a_test")


def _identity_align(sub, wedges, ref, mask, M0, t0, r, dev, apix=None, stats=None, **kw):
    """sta3d.align replaced by the identity: the half-set record is under test, not the search."""
    n = len(M0)
    if stats is not None:
        stats.update(wrap_lo_px=[-2.0] * 3, wrap_hi_px=[2.0] * 3, at_bound=0, at_bound_mask=np.zeros(n, bool))
    return np.asarray(M0, np.float64), np.asarray(t0, np.float64), np.full(n, 0.5, np.float32)


GLOBAL = [dict(cone_range=360, cone_sampling=30, inplane_range=360, inplane_sampling=30, refine=0, iterations=1,
               shift_limit_px=2, shift_modus=2)]


def _codes(rec):
    return {r["code"] for r in rec["reasons"]}


def test_global_first_round_continuation_keeps_the_parents_record(sim, monkeypatch):
    """A SubtomoRefine whose first round is global (360 / 360) but that starts from each half's own average at its
    input poses is not a fresh start: the averages carry those poses' history, so the parent's record is inherited.
    Set fresh, such a run would read "verified" with no reasons and no shared band, hiding (a) a gold_standard-off parent and (b) an imported parent's shared start band one job further down
    (import -> SubtomoRefine -> crop -> SubtomoRefine). The same holds per class with nref 2 (attach_classes)."""
    from celeris import sta3d
    truth, P, crop = sim
    monkeypatch.setattr(sta3d, "align", _identity_align)
    # (a) a gold-standard-off parent: one joint reference to Nyquist
    off, out_off, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id),
                           dict(rounds=json.dumps(GLOBAL), gold_standard=False))
    assert out_off["validation"]["status"] != "verified", out_off["validation"]
    crop_off, _, _ = _run(P, "TomoCropSubvolumes", dict(picks=off.id), dict(box_px=BOX))
    _, out_c, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop_off.id), dict(rounds=json.dumps(GLOBAL)))
    rec = out_c["validation"]
    print("after gold off:", rec["status"], rec["split"], _codes(rec), rec["shared"])
    assert rec["status"] == "unknown", rec
    assert rec["parent"]["inherited"] and rec["parent"]["kind"] == "record"
    assert "fsc_in_shared_band" in _codes(rec)
    assert any(s_["what"].startswith("lineage of") for s_ in rec["shared"])
    assert out_c.get("resolution_not_a_test")
    # (b) import -> SubtomoRefine (default start, unknown by the shared-band rule) -> crop -> SubtomoRefine with a global first round
    first, out_1, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(GLOBAL)))
    assert out_1["validation"]["status"] == "unknown", out_1["validation"]
    crop_1, _, _ = _run(P, "TomoCropSubvolumes", dict(picks=first.id), dict(box_px=BOX))
    _, out_2, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop_1.id), dict(rounds=json.dumps(GLOBAL)))
    rec2 = out_2["validation"]
    print("import route:", rec2["status"], rec2["split"], _codes(rec2), rec2["shared"])
    assert rec2["status"] == "unknown", rec2
    assert rec2["shared_reference_a"] is not None
    # (c) nref 2: every class record inherits too (cc drawn at random per reference: both classes hold particles)
    rng = np.random.default_rng(3)

    def noisy(sub, wedges, ref, mask, M0, t0, r, dev, apix=None, stats=None, **kw):
        M, t, cc = _identity_align(sub, wedges, ref, mask, M0, t0, r, dev, apix=apix, stats=stats)
        return M, t, rng.uniform(0.2, 0.8, len(cc)).astype(np.float32)
    monkeypatch.setattr(sta3d, "align", noisy)
    _, out_k, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop_off.id),
                       dict(rounds=json.dumps(GLOBAL), nref=2, swap=True, seed=1))
    for row in out_k["class_table"]:
        print("class", row["cls"], row["validation"]["status"], _codes(row["validation"]))
        assert row["validation"]["status"] in ("unknown", "compromised"), row["validation"]
        assert row["validation"]["shared_reference_a"] is not None
    assert out_k["validation"]["status"] != "verified" and out_k["validation"]["parent"]["inherited"]


def test_recut_cubes_on_disk(tmp_path):
    """The cubes cut again during a run live in a memory-mapped file in the job's data folder (a dict of 50k cubes of
    64 voxels is ~26 GB of host RAM); reads take them in place of the crop job's; close removes it."""
    from celeris.sta3d_job import Particles

    class _S:
        n, box = 5, 4

        def get(self, idx):
            return torch.zeros((len(idx), 4, 4, 4))
    st = Particles(_S(), spill=str(tmp_path / "subtomo"))
    assert not st.over and st[[0, 1]].abs().sum() == 0
    st.over[3] = np.full((4, 4, 4), 2.5, np.float32)
    path = st.over.path
    assert os.path.exists(path) and st.over and len(st.over) == 1
    v = st[np.arange(5)]
    assert float(v[3].mean()) == 2.5 and float(v[[0, 1, 2, 4]].abs().sum()) == 0
    assert float(st[3].mean()) == 2.5
    st.close()
    assert not os.path.exists(path) and not st.over


def test_ctf_zero_note_on_rise_warnings():
    """SubtomoRefine's own FSC warning for a curve that rises again past its crossing names the CTF zeros of
    tomograms that are not CTF-corrected; other warnings and the shared fscset wording are unchanged."""
    from celeris import fscset
    from celeris.sta3d_job import CTF_ZERO_NOTE, ctf_zero_note
    box_a, k = 192.0, np.arange(49)
    flat = np.clip(1.2 - k / 20, 0, 1) + 0.01 * np.sin(k)
    up = flat.copy()
    up[35:] = 0.4
    res = fscset.resolutions(dict(corrected=flat, loose=flat), box_a)
    w = fscset.set_warnings(res, dict(corrected=up, loose=flat), box_a)
    assert len(w) == 1 and "CTF" not in w[0]
    out = ctf_zero_note(w + ["another warning"])
    assert out[0].startswith(w[0]) and out[0].endswith(CTF_ZERO_NOTE) and "first CTF zero" in out[0]
    assert out[1] == "another warning"
    assert ctf_zero_note(out) == out                                # added once


def test_ctf_off_unchanged(sim, refined, monkeypatch):
    """ctf_model off (given explicitly) is the code path before the CTF: no 3D CTF is made, and the maps are those of
    the default run bit for bit (on a GPU the half maps bit for bit, the weighted map to float32 rounding: the
    FSC-weighting's reductions are not deterministic there)."""
    from celeris import gpu, sta3d

    def boom(*a, **k):
        raise AssertionError("a 3D CTF was made with ctf_model off")
    monkeypatch.setattr(sta3d, "ctf3d", boom)
    truth, P, crop = sim
    j0, out0, _ = refined
    j, out, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(ROUNDS), ctf_model="off"))
    assert j.status == "finished" and out["ctf"] == dict(model="off")
    assert not any("does not test them" in w for w in out["warnings"])         # no CTF note without a CTF
    for name in ("half1_unfil.mrc", "half2_unfil.mrc", "map_nomask.mrc"):
        a, _ = read_mrc(j0.find(name))
        b, _ = read_mrc(j.find(name))
        if name == "map_nomask.mrc" and gpu.is_gpu(gpu.default()):
            assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max(), name
        else:
            assert np.array_equal(a, b), name
    assert out["resolution_a"] == out0["resolution_a"]


def test_refuses_without_defocus(sim, tmp_path):
    """ctf_model raw / flipped without a defocus (no tilt series, no defocus_um, no ctf_file) is refused when the job
    is made, as are an unknown model and defocus values that do not fit the tomograms; defocus_um and a ctf_file are
    read as documented."""
    from celeris.sta3d_job import defocus_values, read_ctf_file
    truth, P, crop = sim
    for m in ("raw", "flipped"):
        with pytest.raises(ValueError, match="defocus_um"):
            jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(ctf_model=m))
    with pytest.raises(ValueError, match="ctf_model"):
        jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(ctf_model="phase"))
    with pytest.raises(ValueError, match="defocus_um"):
        jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(ctf_model="raw", defocus_um="3.5, 4"))
    with pytest.raises(ValueError, match="ctf_file"):
        jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(ctf_model="raw", ctf_file="nowhere.txt"))
    assert defocus_values("3.6", [5, 7]) == {5: 36000.0, 7: 36000.0}
    assert defocus_values("3.6, 4", [7, 5]) == {5: 36000.0, 7: 40000.0}
    assert defocus_values("7:4.0 5:3.6", [5, 7]) == {5: 36000.0, 7: 40000.0}
    p = tmp_path / "ctf.txt"
    p.write_text("# tomogram tilt defocus pre-exposure\n1 3 3.5 1.7\n1 -3 3.6 3.4\n1 0 3.4 0\n2, 0, 4.0\n", encoding="utf-8")
    v = read_ctf_file(str(p))
    assert v[1][0].tolist() == [-3.0, 0.0, 3.0] and v[1][1].tolist() == [36000.0, 34000.0, 35000.0]
    assert v[1][2].tolist() == [3.4, 0.0, 1.7] and v[2][2].tolist() == [0.0]


def test_ctf_raw_job_runs(sim):
    """ctf_model raw with defocus_um on the synthetic project (a -54 / +66 deg wedge about y): the job builds the CTF
    from the wedge's tilts, runs and says what it used."""
    truth, P, crop = sim
    one = [dict(cone_range=0, inplane_range=0, refine=0, iterations=1, shift_limit_px=1, shift_modus=2)]
    j, out, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id),
                       dict(rounds=json.dumps(one), ctf_model="raw", defocus_um="3", dose_per_tilt_e=2.0))
    assert j.status == "finished"
    c = out["ctf"]
    assert c["model"] == "raw" and c["defocus_um"] == [3.0, 3.0] and c["tilts"] == [41]       # -54 .. 66 in 3
    assert "defocus_um 3" in c["sources"]["1"] and "dose-symmetric" in c["sources"]["1"]
    assert c["seconds"] > 0
    assert "CTF: raw" in log
    from celeris.sta3d_job import CTF_STANDING_NOTE
    assert CTF_STANDING_NOTE.format(model="raw") in out["warnings"]            # the FSC does not test the CTF model


def test_ctf_raw_multireference_runs(sim):
    """ctf_model raw with nref 2: the class alignment and the per-class Wiener averages take the
    3D CTF; both classes get maps, the class table and the CTF record."""
    truth, P, crop = sim
    one = [dict(cone_range=0, inplane_range=0, refine=0, iterations=1, shift_limit_px=1, shift_modus=2)]
    j, out, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id),
                       dict(rounds=json.dumps(one), ctf_model="raw", defocus_um="3", dose_per_tilt_e=2.0, nref=2,
                            swap=True, seed=1))
    assert j.status == "finished" and out["nref"] == 2 and out["ctf"]["model"] == "raw"
    assert len(out["class_table"]) == 2 and sum(r["particles"] for r in out["class_table"]) == 600
    assert "CTF: raw" in log
    for r in out["class_table"]:
        if r["particles"] and min(r["halves"]) > 0:
            m, _ = read_mrc(j.find(f"class{r['cls']:02d}_map.mrc"))
            assert np.isfinite(m).all() and float(np.abs(m).max()) > 0


def test_ctf_file_mirrored_tilts(sim, tmp_path):
    """A ctf_file whose tilts span the mirror of the table's asymmetric wedge (-54 / +66 deg: the file's tilt sign
    opposite to Dynamo's ytilt) is warned about; one spanning the wedge itself is not."""
    from celeris import subvol_job as svj
    from celeris.sta3d_job import SubtomoRefineSettings, ctf_setup, mirrored_tilts
    truth, P, crop = sim
    S = svj.load(P, crop.id)
    ks = sorted(int(k) for k in np.unique(S.tomo))
    res = {}
    for name, th in (("same", np.arange(-54.0, 66.1, 3.0)), ("mirror", np.arange(-66.0, 54.1, 3.0))):
        f = tmp_path / f"{name}.txt"
        f.write_text("".join(f"{k} {t:g} 3.0\n" for k in ks for t in th), encoding="utf-8")
        _, _, info = ctf_setup(P, S, SubtomoRefineSettings(ctf_model="raw", ctf_file=str(f)), lambda m: None)
        res[name] = info["warnings"]
    assert res["same"] == []
    assert len(res["mirror"]) == len(ks) and all("mirror of its table wedge" in w for w in res["mirror"])
    assert not mirrored_tilts(np.arange(-60.0, 60.1, 3.0), -60, 60)                 # a symmetric wedge: no test


def test_report_names_the_loose_curve():
    """report.py's methods line says which curve the resolution was read from: the loose-mask FSC when SubtomoRefine's
    mask leak guard fired, the corrected masked FSC otherwise."""
    from types import SimpleNamespace
    from celeris.report import _result_phrases
    j = SimpleNamespace(type="SubtomoRefine", params={})
    loose = " ".join(_result_phrases(j, dict(resolution_solvent_mask_a=12.3, resolution_curve="loose")))
    assert "loose-mask FSC 0.143" in loose and "corrected masked" not in loose
    corr = " ".join(_result_phrases(j, dict(resolution_solvent_mask_a=12.3, resolution_curve="corrected")))
    assert "corrected masked FSC 0.143" in corr


def test_auto_shift_finds_picks_off_by_a_radius(tmp_path):
    """Picks off their particles' centres by about the particle's radius (8 voxels in random directions; the radius in
    the starting map 9 voxels): one iteration of an orientation search with the old fixed 4 px shift limit leaves
    the centres ~4 voxels off; shift_limit_px "auto" (the default global round's: the particle's radius in the
    given mask, sta3d_job.auto_shift_px) brings them to the true centres. The mask is a sphere of 12 + 2 voxels in a
    48 box, so the wrap bound (about 10 voxels) is not what limits the search."""
    from celeris.abinitio import sphere_mask
    from celeris.maputil import write_mrc
    off, box = 8.0, 48
    truth = make_grid_project(str(tmp_path / "dyn"), n=54, snr=1.0, perturb_deg=5.0, side=192, step=64, seed=11,
                              sub_box=box, ref=render(blobs(), box=PARTICLE))
    rng = np.random.default_rng(5)
    u = rng.normal(size=(truth["n"], 3))
    u *= off / np.linalg.norm(u, axis=1, keepdims=True)
    t = dio.read_tbl(truth["table"])
    for k, c in enumerate("xyz"):
        t[c] = t[c].to_numpy() + u[:, k]
    dio.write_tbl(t, truth["table"])
    apix = truth["apix"]
    ref_f, mask_f = str(tmp_path / "ref.mrc"), str(tmp_path / "mask.mrc")
    write_mrc(ref_f, window(torch.as_tensor(truth["ref"]), box).numpy(), apix)
    write_mrc(mask_f, sphere_mask(box, 12.0, 2.0, torch.device("cpu")).float().numpy(), apix)
    P = Project(str(tmp_path / "prj"))
    imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
    crop, out, _ = _run(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=box))
    err = {}
    for lim in (4, "auto"):
        rounds = [dict(cone_range=10, cone_sampling=5, inplane_range=10, inplane_sampling=5, refine=0, iterations=1,
                       shift_limit_px=lim, shift_modus=2)]
        j, o, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id),
                         dict(rounds=json.dumps(rounds), reference_map=ref_f, mask=mask_f))
        assert j.status == "finished"
        picks = P.table(j, "picks").read()
        tag = np.asarray(picks["tag"]).astype(int) - 1
        X = np.stack([picks["x_a"], picks["y_a"], picks["z_a"]], 1)
        err[lim] = np.linalg.norm(X - truth["X"][tag], axis=1) / apix
        if lim == "auto":
            sa = o["shift_auto"]
            assert sa["rounds"] == [1] and 8.0 <= sa["shift_limit_px"] <= 12.0, sa
            assert sa["radius_from"] == "the job's mask", sa                                  # the given mask's radius
            assert sa["separation_px"] == 0.0 and sa["separation_rounds"] == [], sa           # the last round: none
            assert "(auto): " in log and "from the job's mask" in log
            assert o["same_half_close"]["pairs"] == 0 and o["displacement_px"]["median"] > 6.0, o["displacement_px"]
            assert "moved from the picks" in log
        else:
            assert o["shift_auto"] is None
    print({k: (round(float(np.median(v)), 2), round(float((v < 1.5).mean()), 3)) for k, v in err.items()})
    assert np.median(err[4]) > 3.0 and (err[4] < 1.5).mean() < 0.1           # the fixed 4 px: still ~4 voxels off
    assert np.median(err["auto"]) < 1.0 and (err["auto"] < 1.5).mean() > 0.9  # auto: on the true centres


def test_default_rounds_auto_global_only():
    """The default rounds: the global round's shift limit is "auto", the local round's a fixed 4 px; rounds_of
    resolves "auto" to the given value (AUTO_SHIFT_MIN_PX before it is known)."""
    from celeris.sta3d_job import AUTO_SHIFT_MIN_PX, DEFAULT_ROUNDS, auto_rounds, rounds_of
    assert auto_rounds(list(DEFAULT_ROUNDS)) == [0]
    r = rounds_of(json.dumps(list(DEFAULT_ROUNDS)))
    assert r[0].shift_limit_px == AUTO_SHIFT_MIN_PX and r[1].shift_limit_px == 4.0
    r = rounds_of(list(DEFAULT_ROUNDS), auto_px=11.5)
    assert r[0].shift_limit_px == 11.5 and r[1].shift_limit_px == 4.0
    assert rounds_of([dict(shift_limit_px="AUTO", iterations=1)], auto_px=7)[0].shift_limit_px == 7.0


def test_auto_shift_px_caps_and_empty_start():
    """auto_shift_px: the volume-equivalent radius of the starting map's solvent mask (or of a given mask), capped at
    a quarter of the box but never below AUTO_SHIFT_MIN_PX (boxes 12 / 16 under 16: 4 px, not 3 / 4); a start with
    no particle (all zero) gives radius 0, the 4 px floor and a note that says so."""
    from celeris.abinitio import sphere_mask
    from celeris.sta3d_job import AUTO_SHIFT_MIN_PX, auto_shift_px
    cpu = torch.device("cpu")
    for box, rad, want in ((12, 4.0, 4.0), (16, 5.0, 4.0), (24, 7.0, 6.0), (64, 9.0, None)):
        ball = sphere_mask(box, rad, 1.0, cpu).float()
        a = auto_shift_px(ball, 8.0, 40.0)
        assert a["radius_px"] > 0 and a["note"] == "" and a["source"] == "the starting map's solvent mask", a
        assert a["limit_px"] >= AUTO_SHIFT_MIN_PX and a["limit_px"] <= max(AUTO_SHIFT_MIN_PX, box / 4), a
        if want is not None:
            assert a["limit_px"] == want, (box, a)
        else:                                       # uncapped: the radius itself (the mask's edge adds ~1 px)
            assert abs(a["limit_px"] - a["radius_px"]) < 1e-6 and rad <= a["radius_px"] <= rad + 3, a
        m = auto_shift_px(ball, 8.0, 40.0, mask=sphere_mask(box, rad + 1, 1.0, cpu).float())
        assert m["source"] == "the job's mask" and m["radius_px"] > 0, m
    z = auto_shift_px(torch.zeros(24, 24, 24), 8.0, 40.0)
    assert z["radius_px"] == 0 and z["limit_px"] == AUTO_SHIFT_MIN_PX and "no particle" in z["note"], z


def test_same_half_pairs_counts_one_half_only():
    """same_half_pairs: pairs of one tomogram and half set closer than the distance; other halves, other tomograms
    and particles left out of the averages do not count."""
    from celeris.sta3d_job import same_half_pairs
    X = np.array([[0, 0, 0], [10, 0, 0], [0, 0, 0], [500, 0, 0], [505, 0, 0], [0, 0, 0]], float)
    tomo = np.array([1, 1, 1, 1, 1, 2])
    halves = np.array([1, 1, 2, 1, 1, 1])
    n, inp = same_half_pairs(X, tomo, halves, 20.0)
    assert n == 2 and inp.tolist() == [True, True, False, True, True, False]
    n, inp = same_half_pairs(X, tomo, halves, 20.0, used=np.array([1, 0, 1, 1, 1, 1], bool))
    assert n == 1 and inp.tolist() == [False, False, False, True, True, False]
    assert same_half_pairs(X, tomo, halves, 0.0)[0] == 0


def test_default_job_resolves_auto(sim, monkeypatch):
    """A job made with the default rounds resolves the global round's "auto" through the whole run: summary
    shift_auto names round 1, its resolved limit is in the summary's rounds, the local round keeps 4 px, and every
    iteration's history has the same-half pair count and the displacement from the picks (alignment stubbed: the
    poses stay, so this checks the bookkeeping, not the search)."""
    from celeris import sta3d
    from celeris.sta3d_job import AUTO_SHIFT_MIN_PX
    truth, P, crop = sim
    monkeypatch.setattr(sta3d, "align", _identity_align)
    j, o, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), {})
    sa = o["shift_auto"]
    assert sa["rounds"] == [1] and sa["shift_limit_px"] >= AUTO_SHIFT_MIN_PX, sa
    assert o["rounds"][0]["shift_limit_px"] == sa["shift_limit_px"] and o["rounds"][1]["shift_limit_px"] == 4.0
    assert sa["separation_rounds"] == [1] and o["rounds"][0]["separation_px"] == sa["separation_px"] > 0, sa
    assert o["rounds"][1]["separation_px"] == 0.0
    assert all("close_pairs" in h and set(h["displacement_px"]) == {"median", "p90", "max"} for h in o["history"])
    assert set(o["displacement_px"]) == {"median", "p90", "max"}
    assert "same_half_close" in o and "displacement_px" in o


def _lattice(b: int, spacing: int, r: float) -> tuple:
    from celeris.abinitio import sphere_mask
    ball = sphere_mask(b, r, 1.0, torch.device("cpu")).float()
    lat = torch.zeros(b, b, b)
    for dx in range(-2 * spacing, 2 * spacing + 1, spacing):
        for dy in range(-2 * spacing, 2 * spacing + 1, spacing):
            lat += torch.roll(ball, (0, dy, dx), (0, 1, 2))
    slab = torch.zeros(b, b, b)
    slab[b // 2 - 14:b // 2 - 9] = 0.5
    return ball, lat, slab


def test_lattice_start_no_automatic_separation():
    """A start that holds more than one particle (the reviews' probes, box 64 at 8 A/px: balls of radius 7 px on a 2D
    lattice of 14 px spacing, the lattice with a membrane slab, one ball on the slab): its solvent mask reaches the
    box's faces, so no automatic separation, a note naming the mask, and a pair distance under the spacing."""
    from celeris.sta3d_job import SAME_HALF_FRAC, auto_shift_px, neighbour_scale
    b, spacing = 64, 14
    ball, lat, slab = _lattice(b, spacing, 7.0)
    for name, v in (("lattice", lat), ("lattice + slab", lat + slab), ("one particle on a slab", ball + slab)):
        a = auto_shift_px(v, 8.0, 40.0)
        nb = neighbour_scale(a["radius_px"], b, 24.0, crowded=a["crowded"], source=a["source"])
        print(name, round(a["radius_px"], 2), a["limit_px"], nb)
        assert a["crowded"] and nb["separation_px"] == 0.0, (name, a, nb)
        assert nb["note"].startswith("the starting map's solvent mask reaches the box's faces"), nb
        assert SAME_HALF_FRAC * nb["diameter_px"] < spacing, nb
    assert neighbour_scale(0.0, b, 24.0) == dict(diameter_px=48.0, separation_px=0.0, note="no particle radius")
    m = neighbour_scale(30.0, b, 24.0, crowded=True, source="the job's mask")
    assert m["note"].startswith("the job's mask reaches") and m["diameter_px"] == 32.0


def test_single_particle_keeps_automatic_separation():
    """One particle in a box of 1.5, 2 and 2.5x its diameter, at 8 and at 2 A/px: its solvent mask is a few px wider
    than the particle (above a quarter of a 2x box) but never reaches the box's faces, so the automatic separation is
    on, at 0.3 x the diameter capped at half the box."""
    from celeris.abinitio import sphere_mask
    from celeris.sta3d_job import AUTO_SEPARATION_FRAC, auto_shift_px, neighbour_scale
    cpu = torch.device("cpu")
    for apix in (8.0, 2.0):
        for b, ratio in ((48, 1.5), (48, 2.0), (64, 2.0), (64, 2.5), (96, 2.0)):
            a = auto_shift_px(sphere_mask(b, b / ratio / 2, 1.0, cpu).float(), apix, 40.0 if apix >= 5 else 15.0)
            nb = neighbour_scale(a["radius_px"], b, 0.375 * b + 2, crowded=a["crowded"], source=a["source"])
            print(apix, b, ratio, round(a["radius_px"], 2), nb)
            assert not a["crowded"] and nb["note"] == "", (apix, b, ratio, a, nb)
            assert nb["diameter_px"] == 2 * min(a["radius_px"], b / 4), nb
            assert abs(nb["separation_px"] - AUTO_SEPARATION_FRAC * nb["diameter_px"]) < 1e-9 and nb["separation_px"] > 0


def test_auto_separation_rounds():
    """The automatic separation goes to "auto" rounds followed by another round, with no separation_px written in
    the round (a written 0 turns it off) and none for the job."""
    from celeris.sta3d_job import DEFAULT_ROUNDS, auto_separation_rounds
    d = [dict(r) for r in DEFAULT_ROUNDS]
    assert auto_separation_rounds(d) == [0]
    assert auto_separation_rounds(d, job_separation_px=5) == []
    assert auto_separation_rounds([dict(d[0], separation_px=0), d[1]]) == []
    assert auto_separation_rounds([d[0]]) == []                                    # the last round: never
    assert auto_separation_rounds([d[1], d[0], d[0]]) == [1]


def test_same_half_pairs_within_a_class():
    """nref > 1: two particles of one half set in different classes go to different class maps: not a pair."""
    from celeris.sta3d_job import same_half_pairs
    X = np.array([[0, 0, 0], [10, 0, 0], [500, 0, 0], [505, 0, 0]], float)
    one = np.ones(4, np.int64)
    assert same_half_pairs(X, one, one, 20.0)[0] == 2
    assert same_half_pairs(X, one, one, 20.0, cls=np.array([0, 1, 1, 1]))[0] == 1


def test_on_job_gpu_makes_the_jobs_gpu_current(monkeypatch):
    """SubtomoRefine (and the other jobs that pick one GPU by gpu.one_device) run with that GPU as the current device:
    run inline with gpus = another card, kernels that launch on the current device read that card's memory
    (scripts/sta3d_multigpu_check.py; tests/test_tomo_tm.py::test_kernels_on_a_gpu_that_is_not_current on two GPUs)."""
    from celeris import gpu, sta3d_job
    from celeris.project import on_job_gpu
    seen = []
    monkeypatch.setattr(gpu, "one_device", lambda spec: f"dev-of-{spec}")

    class Use:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            seen.append(("in", self.dev))

        def __exit__(self, *e):
            seen.append(("out", self.dev))

    monkeypatch.setattr(gpu, "use", Use)

    class J:
        params = dict(gpus="1")

    @on_job_gpu
    def run(project, job, log=print):
        seen.append("run")
        return 7

    monkeypatch.setattr(gpu, "is_gpu", lambda d: False)
    assert run(None, J()) == 7
    assert seen == [("in", "dev-of-1"), "run", ("out", "dev-of-1")]
    J.params = {}
    seen.clear()
    run(None, J())
    assert seen[0] == ("in", "dev-of-auto")
    J.params = dict(gpus=[0, 2])                           # a list from the api: as the settings read it
    seen.clear()
    run(None, J())
    assert seen[0] == ("in", "dev-of-0,2")
    # a GPU this process does not see: a clear message, before any work
    monkeypatch.setattr(gpu, "one_device", lambda spec: "cuda:3")
    monkeypatch.setattr(gpu, "is_gpu", lambda d: True)
    monkeypatch.setattr(gpu, "count", lambda: 2)
    J.params = dict(gpus="3")
    seen.clear()
    with pytest.raises(ValueError, match="GPU 3 is not one of the 2"):
        run(None, J())
    assert seen == []
    assert sta3d_job.run_subtomo_refine.__wrapped__.__wrapped__.__name__ == "run_subtomo_refine"


PHASE_ROUND = [dict(cone_range=0, cone_sampling=0, inplane_range=360, inplane_sampling=20, refine=1, iterations=3,
                    shift_limit_px=1, shift_modus=2)]


@pytest.fixture(scope="module")
def phase_free(tmp_path_factory):
    """The phantom at poses whose turn about the reference z axis is unknown (each table pose = the truth turned by a
    random angle about that axis, as filament segments of unknown phase): each half set's average at the input poses
    is a cylinder, and a 360 degree in-plane search has a free direction in which each half settles on its own."""
    from dynamo_sim import axis_angle
    d = tmp_path_factory.mktemp("sta3d_phase")
    n = 240
    truth = make_grid_project(str(d / "dyn"), n=n, snr=0.3, perturb_deg=0.0, seed=4, ref=render(blobs(), box=PARTICLE))
    rng = np.random.default_rng(104)
    Mt = truth["M"] @ axis_angle(np.tile([0.0, 0.0, 1.0], (n, 1)), rng.uniform(0, 360, n))
    t = dio.read_tbl(truth["table"])
    t["tdrot"], t["tilt"], t["narot"] = dio.dynamo_angles(Mt)
    dio.write_tbl(t, truth["table"])
    P = Project(str(d / "prj"))
    imp = tomojobs.new_job(P, "TomoImportDynamo", {}, dict(table=truth["table"], tomograms=truth["doc"]))
    tomojobs.tomo_registry()["TomoImportDynamo"].run(P, imp, log=lambda m: None)
    crop, _, _ = _run(P, "TomoCropSubvolumes", dict(picks=imp.id), dict(box_px=BOX))
    return P, crop


def _halves_cc(j):
    h1, _ = read_mrc(j.find("half1_unfil.mrc"))
    h2, _ = read_mrc(j.find("half2_unfil.mrc"))
    return _cc(h1, h2)


def test_join_halves_keeps_one_frame(phase_free):
    """Gold standard from own-half averages with a free direction (the turn about the axis): alone, the two half sets
    settle at different turns - two maps in two frames, FSC near zero. join_halves_a gives both references their
    average coarser than it (RELION's low-resolution join), so the halves stay in one frame; the record notes the
    shared band."""
    P, crop = phase_free
    free, _, _ = _run(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(rounds=json.dumps(PHASE_ROUND)))
    joined, out, log = _run(P, "SubtomoRefine", dict(subvolumes=crop.id),
                            dict(rounds=json.dumps(PHASE_ROUND), join_halves_a=70.0))
    c_free, c_joined = _halves_cc(free), _halves_cc(joined)
    band = [P.summary_of(j)["history"][-1]["fsc_band_mean"] for j in (free, joined)]
    assert c_joined > 0.95 and c_joined > c_free + 0.05, (c_free, c_joined)    # (the shared cylinder: free ~0.89)
    assert band[0] < 0.15 and band[1] > 0.4, band                               # (seed 4: 0.007 vs 0.589)
    assert "share their average coarser than 70" in log
    sh = [x for x in P.summary_of(joined)["validation"]["shared"] if "join_halves_a" in str(x)]
    assert sh, P.summary_of(joined)["validation"]
    assert not [x for x in P.summary_of(free)["validation"]["shared"] if "join_halves_a" in str(x)]
    with pytest.raises(ValueError, match="join_halves_a"):
        jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(join_halves_a=-5.0))
    # several references: each class's references would share the halves' average, so check_halves could report
    # classes as found by each half set alone when they share that band - refused
    with pytest.raises(ValueError, match="nref 2: joining the halves works with one reference only"):
        jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(join_halves_a=70.0, nref=2))
    jobs.new_job(P, "SubtomoRefine", dict(subvolumes=crop.id), dict(join_halves_a=0.0, nref=2))


def test_join_low_joins_only_the_coarse_shells():
    """join_low: shells below k_join are the two maps' average in both, the finer shells each map's own; references()
    with k_join 0 (or gold standard off) is the unjoined path."""
    g = torch.Generator().manual_seed(0)
    b, kj = 24, 5.0
    h1, h2 = torch.randn(b, b, b, generator=g), torch.randn(b, b, b, generator=g)
    j1, j2 = sj.join_low(h1, h2, kj)
    kz = torch.fft.fftfreq(b)[:, None, None] * b
    ky = torch.fft.fftfreq(b)[None, :, None] * b
    kx = torch.fft.rfftfreq(b)[None, None, :] * b
    lo = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2) < kj
    F1, F2, G1, G2 = (torch.fft.rfftn(x) for x in (h1, h2, j1, j2))
    assert torch.allclose(G1[lo], G2[lo], atol=1e-3) and torch.allclose(G1[lo], 0.5 * (F1 + F2)[lo], atol=1e-3)
    assert torch.allclose(G1[~lo], F1[~lo], atol=1e-3) and torch.allclose(G2[~lo], F2[~lo], atol=1e-3)
    monkey = sj.REF_FSC_WEIGHT
    try:
        sj.REF_FSC_WEIGHT = False
        r = sj.references(h1, h2, None, True, 0.0)
        assert torch.equal(r[0], h1) and torch.equal(r[1], h2)
        r = sj.references(h1, h2, None, False, kj)                      # (one joint reference: nothing to join)
        assert torch.allclose(r[0], 0.5 * (h1 + h2)) and torch.equal(r[0], r[1])
    finally:
        sj.REF_FSC_WEIGHT = monkey


def test_wrap_warning_by_shift_mode():
    """The mask-wrap warning: when the turned mask leaves less than a pixel of shift on an axis and the round asks for
    shifts - shift_modus 0 (no limit) whatever shift_limit_px holds, or a limit > 0 with modus 1 / 2 - naming the
    round's own limit; never for a round that asks for no shift."""
    from celeris.sta3d import Round
    tight, room = ([-3, 0, -3], [3, 0, 3]), ([-3, -3, -3], [3, 3, 3])
    for modus, lim, want in ((0, 0.0, "no shift limit"), (0, 5.0, "no shift limit"),
                             (1, 4.0, "limit 4.0 px about the first crop's centre"),
                             (2, 2.0, "limit 2.0 px per iteration")):
        w = sj.wrap_warning(1, Round(shift_modus=modus, shift_limit_px=lim), *tight)
        assert w and w.startswith("round 2: shifts searched only within x -3 .. 3, y 0 .. 0") and f"({want})" in w, w
        assert sj.wrap_warning(1, Round(shift_modus=modus, shift_limit_px=lim), *room) is None
    for modus in (1, 2):
        assert sj.wrap_warning(0, Round(shift_modus=modus, shift_limit_px=0.0), *tight) is None


def test_new_dynamo_rows_are_x_y_z(tmp_path):
    """Picks that are not a Dynamo import (TomoPick / TomoRefine3D picks): the refined table's x, y, z (+ dx, dy, dz)
    are the tomogram's x, y, z voxels. Tomogram.to_voxel returns z y x, and the table had them unreversed: a centre
    at voxel (150.2, 30.7, 12.4) of a 200 x 120 x 40 tomogram was written as (12.4, 30.7, 150.2)."""
    import types

    import pandas as pd

    from celeris.tomo_pick import Tomogram
    a = 10.0
    fr = Tomogram(torch.empty((40, 120, 200), device="meta"), (a, a, a), 0.0)        # nz, ny, nx
    vox = np.array([[150.2, 30.7, 12.4], [20.0, 100.0, 35.0]])                       # 0-based x y z voxels
    X = fr.to_angstrom(vox[:, ::-1])
    T = sj.DynamoTables.__new__(sj.DynamoTables)
    T.dir = str(tmp_path)
    T.S = types.SimpleNamespace(tomo=np.array([0, 0]), n=2)
    T.imported, T.frames = False, {0: fr}
    cols = np.zeros((2, 41))
    cols[:, 0] = [1, 2]
    T.base = pd.DataFrame(cols, columns=dio._names(41))
    T.d0, T.a_t = np.zeros((2, 3)), np.ones(2)
    p = T.write(1, np.repeat(np.eye(3)[None], 2, 0), X, np.zeros((2, 3)), np.zeros(2), np.ones(2, bool),
                np.array([1, 2]))
    t = dio.read_tbl(p)
    got = dio.centre_voxel(t[["x", "y", "z"]].to_numpy(), t[["dx", "dy", "dz"]].to_numpy())
    assert np.abs(got - vox).max() < 1e-3, got


def test_dynamo_tables_refuse_duplicate_keys_and_scale_shifts_per_row():
    """DynamoTables' join onto an imported table. A (tomogram, tag) pair twice in the table: joined on it, one
    particle took the other row's position - the table is not the base then (new rows, with a note). Column 36
    varying inside a tomogram: each row's refined shift is in its own pixel size, not the tomogram's median."""
    import pandas as pd
    cols = np.zeros((8, 41))
    cols[:, 0] = [1, 2, 3, 4, 5, 6, 4, 8]                # row 6 carries row 3's tag
    cols[:, 19] = 3
    cols[:, 23] = np.arange(8) * 10.0                    # x
    t = pd.DataFrame(cols, columns=dio._names(41))
    tomo, tag = np.full(8, 3), np.array([1, 2, 3, 4, 5, 6, 4, 8])
    rows, why = sj.DynamoTables.table_rows(t, tomo, tag)
    assert rows is None and "not unique" in why
    rows, why = sj.DynamoTables.table_rows(t, tomo[:3], tag[:3])       # (particles of unique rows only: joined)
    assert rows == [0, 1, 2] and why == ""
    t.loc[6, "tag"] = 7
    rows, why = sj.DynamoTables.table_rows(t, tomo, np.array([1, 2, 3, 4, 5, 6, 7, 8]))
    assert rows == list(range(8)) and why == ""
    assert sj.DynamoTables.table_rows(t, tomo, np.array([1, 2, 3, 4, 5, 6, 7, 99])) == (None, "")   # other picks
    assert sj.DynamoTables.table_rows(t, tomo[:2], np.array([5, 5]))[0] is None                 # a particle twice
    # column 36: 4 of 8 rows at 21.6 A in a tomogram whose median is 10.8 A
    t["apix"] = [10.8, 21.6, 10.8, 21.6, 0.0, 21.6, 10.8, 21.6]
    a = sj.DynamoTables.row_apix(t, np.full(8, 10.8), 0.0)
    assert np.allclose(a, [10.8, 21.6, 10.8, 21.6, 10.8, 21.6, 10.8, 21.6])
    assert np.allclose(sj.DynamoTables.row_apix(t, np.full(8, 10.8), 5.4), 10.8)      # (the import's apix given)
    # a move of 10.8 A along x: every row reads back 10.8 A by its own column 36
    T = sj.DynamoTables.__new__(sj.DynamoTables)
    import tempfile
    T.dir = tempfile.mkdtemp()
    T.S, T.imported, T.base = None, True, t
    T.d0, T.a_t = np.zeros((8, 3)), a
    p = T.write(1, np.repeat(np.eye(3)[None], 8, 0), np.zeros((8, 3)), np.tile([10.8, 0, 0], (8, 1)), np.zeros(8),
                np.ones(8, bool), np.ones(8))
    back = dio.read_tbl(p)
    assert np.allclose(back["dx"].to_numpy() * a, 10.8, atol=1e-4)
