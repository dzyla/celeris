# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What changes between frames of a Model along a motion (morphcontacts.py), on a synthetic model with known answers
(CPU only, no map). Bonds by PISA's rules (interfaces.py through studio_analysis), contacts by ChimeraX's:

- a Lys moved 4 A away from an Asp of another chain: the salt bridge, both NZ - OD H-bonds and the residue contact are
  lost, carried by the backbone (the C-alpha atoms move 4 A apart), between two bodies and two chains;
- a Gly of a third chain moved 3.5 A toward a Gly: a backbone N - O hydrogen bond and a contact are gained (backbone);
- a Ser side chain turned 180 degrees about CA - CB: an OG - OD1 hydrogen bond to an Asn is gained with the C-alpha atoms
  still - model only at 6 A, a finding at 3 A; its contact's gap moves 0.95 -> 0.40 A, less than the margin (borderline);
- PISA's interfaces per frame between the bodies (analyze with parts) and the chains, at both frames;
- the noise floor: two "half fits" (one frame and a copy with 0.05 A noise) give a small floor, so the real changes are
  above it; a floor of 5 A puts every change and every mover within noise;
- the files a run writes (overview, end comparisons), the dashboard endpoints (a pair, the steps), an older job's
  version-1 file recomputed on request.

    CELERIS_DEVICE=cpu pytest -q tests/test_morph_contacts.py
"""
import csv
import json
import os
import time

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import morphcontacts as mc


@pytest.fixture(autouse=True)
def _no_mount_command(monkeypatch):
    """The tests record subprocess.Popen (_Popen); where there is no /proc (Windows, macOS) fsinfo.fs_type asks `mount`
    through the same module and would get the recording instead of a process."""
    from celeris import fsinfo
    monkeypatch.setattr(fsinfo, "_mount_table", lambda: "")

# (chain, number, residue name, atom name, x, y, z) of frame A; MOVED: per (chain, number) the change in frame B
ATOMS = [
    ("A", "1", "ASP", "CA", 0.0, 0, 0), ("A", "1", "ASP", "CB", 1.5, 0, 0), ("A", "1", "ASP", "CG", 3.0, 0, 0),
    ("A", "1", "ASP", "OD1", 3.7, 1.0, 0), ("A", "1", "ASP", "OD2", 3.7, -1.0, 0),
    ("B", "1", "LYS", "NZ", 6.7, 1.0, 0), ("B", "1", "LYS", "CE", 8.2, 1.0, 0), ("B", "1", "LYS", "CD", 9.7, 1.0, 0),
    ("B", "1", "LYS", "CG", 11.2, 1.0, 0), ("B", "1", "LYS", "CB", 12.7, 1.0, 0), ("B", "1", "LYS", "CA", 14.2, 1.0, 0),
    ("A", "10", "GLY", "N", 0.0, 40, 0), ("A", "10", "GLY", "CA", -1.46, 40, 0),
    ("C", "20", "GLY", "O", 6.4, 40, 0), ("C", "20", "GLY", "C", 7.63, 40, 0), ("C", "20", "GLY", "CA", 8.4, 41.3, 0),
    ("A", "30", "SER", "CA", 0.0, 80, 0), ("A", "30", "SER", "CB", 1.53, 80, 0), ("A", "30", "SER", "OG", 2.24, 78.77, 0),
    ("A", "40", "ASN", "OD1", 3.64, 83.65, 0), ("A", "40", "ASN", "CG", 4.26, 84.72, 0), ("A", "40", "ASN", "ND2", 5.59, 84.72, 0),
    ("A", "40", "ASN", "CB", 4.26, 86.24, 0), ("A", "40", "ASN", "CA", 5.26, 87.39, 0),
]


def _model(rows):
    n = len(rows)
    return mv.Model(xyz=np.array([r[4:] for r in rows], np.float32), element=np.array([r[3][0] for r in rows]),
                    b=np.zeros(n, np.float32), occ=np.ones(n, np.float32), name=np.array([r[3] for r in rows]),
                    resname=np.array([r[2] for r in rows]), chain=np.array([r[0] for r in rows]),
                    resseq=np.array([r[1] for r in rows]), het=np.zeros(n, bool))


def frames():
    a = _model(ATOMS)
    b = mv.subset(a, np.arange(len(a)))
    x = a.xyz.copy()
    ch, num, nm = a.chain.astype(str), a.resseq.astype(str), a.name.astype(str)
    x[(ch == "B") & (num == "1")] += [4.0, 0, 0]                    # the Lys 4 A away
    x[(ch == "C") & (num == "20")] -= [3.5, 0, 0]                   # the Gly 3.5 A toward A:10
    x[(ch == "A") & (num == "30") & (nm == "OG")] = [2.24, 81.23, 0]   # the Ser's OG turned 180 deg about CA - CB
    b.xyz = x
    return a, b


META = {"A:1": dict(body=1, hinge=False), "B:1": dict(body=2, hinge=True), "A:10": dict(body=1, hinge=False),
        "C:20": dict(body=1, hinge=False), "A:30": dict(body=1, hinge=False), "A:40": dict(body=1, hinge=False)}


def _pairs(c, kind, change, status="change"):
    return sorted((r["chain1"] + ":" + r["res1"], r["atom1"], r["chain2"] + ":" + r["res2"], r["atom2"], r["support"])
                  for r in c["changes"] if r["kind"] == kind and r["change"] == change and r["status"] == status)


def _compare(a, b, res=6.0, floor=None, notes=()):
    FA, FB = mc.Frame(a), mc.Frame(b)
    cur = mc.curves([mc.interfaces_of(a, META, "cpu"), mc.interfaces_of(b, META, "cpu")])
    return mc.compare(FA, FB, META, res, list(notes), frames=(1, 2), floor=floor, curve=cur)


def test_known_gains_and_losses():
    a, b = frames()
    c = _compare(a, b, notes=["The job warns: the motion does not reproduce."])
    assert _pairs(c, "hbond", "gained") == [("A:10", "N", "C:20", "O", "backbone"), ("A:30", "OG", "A:40", "OD1", "side chain")]
    assert _pairs(c, "hbond", "lost") == [("A:1", "OD1", "B:1", "NZ", "backbone"), ("A:1", "OD2", "B:1", "NZ", "backbone")]
    assert _pairs(c, "salt_bridge", "lost") == [("A:1", "OD1", "B:1", "NZ", "backbone")]
    assert _pairs(c, "salt_bridge", "gained") == []
    assert [(p[0], p[2]) for p in _pairs(c, "contact", "gained")] == [("A:10", "C:20")]
    assert [(p[0], p[2]) for p in _pairs(c, "contact", "lost")] == [("A:1", "B:1")]
    # the Ser / Asn contact: gap 0.95 -> 0.40 A, a crossing smaller than the margin (no floor here)
    assert [(p[0], p[2]) for p in _pairs(c, "contact", "gained", "borderline")] == [("A:30", "A:40")]
    assert c["counts"]["contact"]["borderline"] == 1 and c["floor"] is None
    rows = {(r["kind"], r["change"], r["res1"], r["atom1"]): r for r in c["changes"]}
    hb = rows[("hbond", "gained", "10", "N")]
    assert hb["atoms"] == "backbone-backbone" and hb["interface"] and hb["donor"] == 1 and hb["finding"]
    assert hb["d_a"] == pytest.approx(6.4, abs=0.01) and hb["d_b"] == pytest.approx(2.9, abs=0.01)
    sc = rows[("hbond", "gained", "30", "OG")]
    assert sc["atoms"] == "side chain-side chain" and sc["ca_change"] == 0 and sc["model_only"] and not sc["finding"]
    assert sc["d_b"] == pytest.approx(2.8, abs=0.02) and sc["d_a"] >= 4.5 and sc["status"] == "change"
    sb = rows[("salt_bridge", "lost", "1", "OD1")]
    assert sb["d_a"] == pytest.approx(3.0, abs=0.01) and sb["d_b"] == pytest.approx(7.0, abs=0.01)
    assert sb["ca_change"] == pytest.approx(4.0, abs=0.05) and sb["finding"] and sb["inter_body"] and sb["hinge"]
    cn = c["counts"]["hbond"]
    assert (cn["gained"], cn["gained_backbone"], cn["gained_findings"], cn["gained_model_only"]) == (2, 1, 1, 1)
    # at 3 A side chains are placed: the side-chain change is no longer model only - but without a noise floor only
    # backbone changes are findings (a floor makes it one: test_noise_floor)
    c3 = _compare(a, b, res=3.0)
    assert [(r["model_only"], r["finding"]) for r in c3["changes"] if r["res1"] == "30" and r["status"] == "change"] == [(False, False)]
    assert "side chains can be placed" in c3["caveats"][0]
    # caveats: the resolution, no floor, then the job's own warning
    cv = c["caveats"]
    assert "6.0 Å" in cv[0] and "model only" in cv[0] and "no noise floor" in cv[1] and "reproduce" in cv[2]
    # PISA's interfaces at both frames: bodies 1|2 (A:1 - B:1) buried then gone, chains A|C appear
    I = c["interfaces"]
    assert list(I) == ["bodies", "chains"]
    bp = {p["pair"]: p for p in I["bodies"]["pairs"]}
    assert bp["1|2"]["area_a"] > 10 and bp["1|2"]["area_b"] == 0 and bp["1|2"]["salt_a"] >= 1 and bp["1|2"]["salt_bridge_lost"] == 1
    assert {p["pair"]: p["hbond_gained"] for p in I["bodies"]["within"]} == {"1|1": 2}
    cp = {p["pair"]: p for p in I["chains"]["pairs"]}
    assert cp["A|B"]["d_area"] < -10 and cp["A|C"]["area_a"] == 0 and cp["A|C"]["area_b"] > 10 and cp["A|C"]["hbonds_b"] == 1
    # top movers: the Lys (4 A), then the Gly of chain C (3.5 A); the Ser's C-alpha did not move but its OG did
    top = c["movers"]["top"]
    assert (top[0]["chain"], top[0]["res"], top[0]["moved_a"]) == ("B", "1", 4.0) and top[0]["body"] == 2 and top[0]["hinge"]
    assert (top[1]["chain"], top[1]["res"], top[1]["moved_a"]) == ("C", "20", 3.5) and "within_noise" not in top[0]
    ser = next(m for m in top if m["res"] == "30")
    assert ser["moved_a"] == 0 and ser["atom_max_a"] == pytest.approx(2.46, abs=0.01)
    assert [x["chain"] for x in c["movers"]["per_chain"]] == ["B", "C", "A"]
    assert {x["body"]: x["top"]["res"] for x in c["movers"]["per_body"]} == {1: "20", 2: "1"}


def test_noise_floor():
    a, b = frames()
    noisy = mv.subset(a, np.arange(len(a)))
    noisy.xyz = a.xyz + np.random.default_rng(3).normal(0, 0.05, a.xyz.shape).astype(np.float32)
    F1, F2 = mc.Frame(a), mc.Frame(noisy)
    fl = mc.floor_of(F1, F2, META, 2, 1, (mc.interfaces_of(a, META, "cpu"), mc.interfaces_of(noisy, META, "cpu")), 6.0)
    assert fl["frame"] == 2 and fl["half_fitted"] == 1 and fl["other_half"] == 2
    assert 0 < fl["delta_a"]["side_chain"] < 0.4 and 0 < fl["ca_a"] < 0.3 and len(fl["ca_per_residue"]) == 6
    assert {p["pair"] for p in fl["interfaces"]["bodies"]} == {"1|2"}
    c = _compare(a, b, floor=fl)
    # every real change is far above that floor: a change, with its size in floors
    ch = [r for r in c["changes"] if r["kind"] == "hbond"]
    assert all(r["status"] == "change" and r["vs_floor"] > 3 for r in ch)
    assert c["counts"]["contact"]["within_noise"] == 0 and c["counts"]["contact"]["borderline"] == 0
    ser = next(r for r in c["changes"] if r["kind"] == "contact" and r["res1"] == "30")
    assert ser["status"] == "change" and ser["model_only"] and not ser["finding"]   # (above the floor, but model only at 6 A)
    assert "Noise floor" in c["caveats"][1] and c["floor"]["delta_a"] == fl["delta_a"] and "ca_per_residue" not in c["floor"]
    assert c["movers"]["top"][0]["within_noise"] is False and c["movers"]["above_floor"] == 2
    assert c["interfaces"]["bodies"]["pairs"][0]["area_within_noise"] is False
    c3 = _compare(a, b, res=3.0, floor=fl)
    assert [r["finding"] for r in c3["changes"] if r["res1"] == "30" and r["kind"] == "hbond"] == [True]
    # a floor of 5 A: every change and every mover is within noise, nothing is a finding
    big = dict(fl, delta_a=dict(backbone=5.0, side_chain=5.0), ca_a=5.0, ca_pair_a=5.0, ca_per_residue=[5.0] * 6)
    c5 = _compare(a, b, floor=big)
    assert c5["changes"] and all(r["status"] == "within_noise" and not r["finding"] for r in c5["changes"])
    assert all(m["within_noise"] for m in c5["movers"]["top"]) and c5["movers"]["above_floor"] == 0
    assert sum(c5["counts"][k]["gained"] + c5["counts"][k]["lost"] for k in mc.KINDS) == 0


def test_no_change():
    a, _ = frames()
    F = mc.Frame(a)
    c = mc.compare(F, F, META, 6.0, frames=(1, 1))
    assert c["changes"] == [] and c["counts"]["hbond"]["kept"] == c["counts"]["hbond"]["first"] == 2
    # a peptide's neighbours (within four bonds) are never contacts (studio_analysis.contacts)
    rows = [("A", "1", "GLY", "N", 0.0, 0, 0), ("A", "1", "GLY", "CA", 1.45, 0, 0), ("A", "1", "GLY", "C", 2.0, 1.4, 0),
            ("A", "1", "GLY", "O", 1.3, 2.4, 0), ("A", "2", "GLY", "N", 3.3, 1.5, 0), ("A", "2", "GLY", "CA", 4.0, 2.8, 0)]
    assert mc.Frame(_model(rows)).con == {}


def _job(tmp_path):
    from celeris import project as pj
    prj = pj.Project(str(tmp_path / "p"))
    j = prj.new_job("ModelMorph", {}, [], "t")
    a, b = frames()
    mid = mv.subset(a, np.arange(len(a)))
    mid.xyz = (a.xyz + b.xyz) / 2
    os.makedirs(os.path.join(j.path, "frames"))
    for k, m in enumerate((a, mid, b)):
        mv.write_pdb(os.path.join(j.path, "frames", f"frame_{k:02d}.pdb"), m)
    with open(j.out("displacement.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chain", "residue", "name", "domain", "strain_a", "hinge"])
        for key, v in META.items():
            w.writerow([*key.split(":"), "", v["body"], 0, int(v["hinge"])])
    summ = dict(frames=3, frames_res_a=6.0, anchor_frame=2, kind="bins", frames_label="bins (reconstructed, cross-validated)",
                warnings=["the frames move along mode 1, which does not reproduce between the half sets: that motion is noise"],
                cross_validation=dict(tested=True))
    return prj, j, (a, mid, b), summ


def _client(prj):
    from fastapi import FastAPI
    from fastapi.responses import Response
    from fastapi.testclient import TestClient
    from celeris.latent_api import router
    app = FastAPI()
    app.include_router(router(lambda: prj, lambda p, fulls, opts, prefix, build: build(),
                              lambda data, ae: Response(data, media_type="application/octet-stream")))
    return TestClient(app)


class _Popen:
    """morphcontacts.start's process, recorded instead of started (the test runs the worker, mc._main, itself). Any
    other process (a GPU listing by a thread another test left running in this worker) starts as usual: patched for the
    whole process, it was counted as the computation's (len(calls) 2 under xdist)."""
    def __init__(self, calls):
        self.calls, self.real = calls, mc.subprocess.Popen

    def __call__(self, args, **kw):
        if "celeris.morphcontacts" not in [str(a) for a in args]:
            return self.real(args, **kw)
        self.calls.append(list(args))
        return type("P", (), {"pid": os.getpid(), "wait": lambda self: 0})()


def _worker(calls):
    """Run the recorded worker here (python -m celeris.morphcontacts ROOT JOB --what X)."""
    args = calls[-1]
    assert args[1:3] == ["-m", "celeris.morphcontacts"]
    mc._main(args[3:])


def test_files_and_endpoint(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mc.subprocess, "Popen", _Popen(calls))
    prj, j, (a, mid, b), summ = _job(tmp_path)
    noisy = mv.subset(mid, np.arange(len(mid)))
    noisy.xyz = mid.xyz + np.random.default_rng(1).normal(0, 0.05, mid.xyz.shape).astype(np.float32)
    # the job's own result, as run_model_morph writes it: the overview, frame 1 vs the last and each end vs the anchor
    out = mc.write_job(j, [a, mid, b], mc.meta_from_csv(j.find("displacement.csv")), 6.0, summ, 2, summ["frames_label"],
                       half=(mid, noisy, 1), dev="cpu")
    ov = out["overview"]
    assert [c["frames"] for c in ov["comparisons"]] == [[1, 3], [1, 2], [2, 3]] and ov["floor"]["frame"] == 2
    assert {"bodies", "chains"} <= set(ov["curves"]) and len(ov["curves"]["chains"][0]["area"]) == 3
    for x in ("f01_f03", "f01_f02", "f02_f03"):
        assert j.find(f"contacts_{x}.json") and j.find(f"contacts_{x}.csv")
    with open(j.find("contacts_f01_f03.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"d_f1", "d_f3", "status", "vs_floor", "model_only", "finding"} <= set(rows[0])
    summ["contacts"] = mc.short(ov, out["first"])
    assert summ["contacts"]["floor"] and summ["contacts"]["hbond"]["gained"] == 2
    assert summ["contacts"]["top_movers"][0].startswith("B:1 LYS 4.0")
    prj.set_status(j, "finished", summ)
    cl = _client(prj)
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()
    assert d["source"] == "job" and d["frames"] == [1, 3] and d["n_frames"] == 3 and d["csv"].endswith("j001_contacts_f01_f03.csv")
    assert d["overview"]["floor"]["frame"] == 2 and "ca_per_residue" not in d["overview"]["floor"]
    assert any("not reproduce" in x for x in d["caveats"]) and any("Noise floor" in x for x in d["caveats"])
    # a pair the job did not write: computed from the frames' files with the job's floor in a process of its own,
    # cached in data/NNN/contacts/
    d2 = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=3, b=1)).json()
    assert d2["state"] == "computing" and d2["frames"] == [3, 1] and len(calls) == 1 and calls[0][-1] == "3-1"
    _worker(calls)
    assert mc.progress_of(j)["state"] == "done"
    d2 = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=3, b=1)).json()
    assert len(calls) == 1 and d2["source"] == "request" and d2["frames"] == [3, 1] and d2["csv"] == "data/001/contacts/f03_f01.csv"
    assert d2["floor"] and os.path.exists(os.path.join(j.data_path, "contacts", "f03_f01.json"))
    assert d2["movers"]["top"][0]["moved_a"] == pytest.approx(4.0, abs=0.01)
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=3, b=1)).json()["key"] == d2["key"]
    assert cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()["state"] == "computing"
    assert calls[-1][-1] == "steps"
    _worker(calls)
    st = cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()
    assert len(calls) == 2 and [r["frames"] for r in st["steps"]] == [[1, 2], [2, 3]] and st["floor"]
    assert st["steps"][0]["ca_rms_a"] > 0 and set(st["steps"][0]["hbond"]) == {"gained", "lost", "findings", "small"}
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=1, b=1)).status_code == 400
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=1, b=9)).status_code == 400
    other = prj.new_job("Import", {}, [], "x")
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=other.name)).status_code == 400
    assert cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=other.name)).status_code == 400


def test_frame_files_in_frame_order(tmp_path):
    """frame_files orders by the frame number: a path of 100 or more frames (frame_100.pdb) comes after frame_99, not
    between frame_10 and frame_11 as a string sort puts it."""
    class _J:
        path = str(tmp_path)
    os.makedirs(tmp_path / "frames")
    for f in range(1, 102):
        open(tmp_path / "frames" / f"frame_{f:02d}.pdb", "w", encoding="utf-8").close()
    open(tmp_path / "frames" / "frame_01.mrc", "w", encoding="utf-8").close()
    names = [os.path.basename(p) for p in mc.frame_files(_J())]
    assert len(names) == 101 and names[:2] == ["frame_01.pdb", "frame_02.pdb"]
    assert names[-3:] == ["frame_99.pdb", "frame_100.pdb", "frame_101.pdb"]


def test_older_job_on_request(tmp_path, monkeypatch):
    """A job made before version 2 (its contacts.json has version 1, no floor): the overview and the pair are made on
    request from its frames, with "no noise floor" said."""
    calls = []
    monkeypatch.setattr(mc.subprocess, "Popen", _Popen(calls))
    prj, j, _, summ = _job(tmp_path)
    with open(j.out("contacts.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=1, frames=[1, 3], changes=[]), f)
    summ.update(kind="series", frames_label="series (not cross-validated)", cross_validation=dict(tested=False, note="x"))
    prj.set_status(j, "finished", summ)
    assert _client(prj).get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()["state"] == "computing"
    _worker(calls)
    d = _client(prj).get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()
    assert d["source"] == "request" and d["overview"]["source"] == "request" and d["floor"] is None
    assert any("no noise floor" in x for x in d["caveats"]) and d["overview"]["curves"]["chains"]
    assert os.path.exists(os.path.join(j.data_path, "contacts", "overview.json"))


def test_contacts_in_a_process_of_their_own(tmp_path, monkeypatch):
    """Check that requests return immediately when contacts.json is absent and polling starts only one process per job.
    The page must receive progress and failure reports and allow a retry."""
    calls = []
    monkeypatch.setattr(mc.subprocess, "Popen", _Popen(calls))
    computed = []
    real = mc.overview
    monkeypatch.setattr(mc, "overview", lambda *a, **k: computed.append(1) or real(*a, **k))
    prj, j, _, summ = _job(tmp_path)
    prj.set_status(j, "finished", summ)
    cl = _client(prj)
    t0 = time.time()
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()
    assert time.time() - t0 < 5 and not computed and not os.path.exists(os.path.join(j.data_path, "contacts", "overview.json"))
    assert d["state"] == "computing" and d["frames"] == [1, 3] and d["estimate_s"] > 0 and d["running"] == "1-3"
    for _ in range(3):        # the page polling, the same pair or another: the running process, not a second one
        assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()["state"] == "computing"
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=2, b=3)).json()
    assert d["state"] == "computing" and d["what"] == "2-3" and d["running"] == "1-3"
    assert cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()["state"] == "computing"
    assert len(calls) == 1 and calls[0][3:] == [prj.root, j.name, "--what", "1-3"] and not computed
    _worker(calls)
    assert computed == [1]
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()
    assert d["source"] == "request" and d["frames"] == [1, 3] and len(calls) == 1
    # the next pair: its own process (the overview is kept: not measured again)
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=2, b=3)).json()["state"] == "computing"
    assert len(calls) == 2 and calls[1][-1] == "2-3"
    _worker(calls)
    assert computed == [1] and cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=2, b=3)).json()["frames"] == [2, 3]
    # a failure shows; the page's Try again (retry=1) starts it again
    monkeypatch.setattr(mc, "steps", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory")))
    assert cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()["state"] == "computing"
    with pytest.raises(RuntimeError):
        _worker(calls)
    d = cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()
    assert d["state"] == "failed" and "no memory" in d["error"] and len(calls) == 3
    assert cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name, retry=1)).json()["state"] == "computing"
    assert len(calls) == 4
    # a process that died without a word: failed, not "computing" for ever
    mc._write_progress(j, state="running", what="steps", pid=2 ** 22 + 12345, started=time.time())
    d = cl.get("/api/project/latent/morph/contacts/steps", params=dict(job=j.name)).json()
    assert d["state"] == "failed" and "stopped" in d["error"]


def test_only_an_editor_starts_a_computation(tmp_path, monkeypatch):
    """A project with users: a viewer's request (a GET) starts no process - it reads computed files and a computation
    an editor started; an editor's request starts one."""
    from celeris import access
    calls = []
    monkeypatch.setattr(mc.subprocess, "Popen", _Popen(calls))
    prj, j, _, summ = _job(tmp_path)
    prj.set_status(j, "finished", summ)

    def as_user(role):
        return access._current.set(dict(user=dict(id="u9", name="X", role=role), root=prj.root))
    tok = as_user("viewer")
    try:
        d = mc.request(prj, j)
        assert d["state"] == "failed" and d.get("refused") and "editor" in d["error"] and not calls
        assert mc.request(prj, j, retry=True)["state"] == "failed" and not calls
    finally:
        access._current.reset(tok)
    tok = as_user("editor")
    try:
        assert mc.request(prj, j)["state"] == "computing" and len(calls) == 1
    finally:
        access._current.reset(tok)
    tok = as_user("viewer")
    try:                      # (the editor's computation, running: the viewer sees it; then its result)
        assert mc.request(prj, j)["state"] == "computing" and len(calls) == 1
        _worker(calls)
        assert mc.request(prj, j)["frames"] == [1, 3] and len(calls) == 1
    finally:
        access._current.reset(tok)
    assert mc.request(prj, j, 2, 3)["state"] == "computing"           # (no users: as before)


def test_hung_worker_ends_in_failed(tmp_path, monkeypatch):
    """A worker alive but far past its estimate (a hung read on a network disk): failed, not "computing" for ever -
    for its own pair the page's Try again stops it and starts it again; another pair's request does so at once."""
    calls, stopped = [], []
    monkeypatch.setattr(mc.subprocess, "Popen", _Popen(calls))
    monkeypatch.setattr(mc, "_stop", stopped.append)
    prj, j, _, summ = _job(tmp_path)
    prj.set_status(j, "finished", summ)
    cl = _client(prj)
    alive = os.getpid()
    mc._write_progress(j, state="running", what="1-3", pid=alive, started=time.time() - 30, estimate_s=20.0)
    assert cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()["state"] == "computing"
    old = time.time() - mc.STALL_MIN_S - 5
    mc._write_progress(j, state="running", what="1-3", pid=alive, started=old, estimate_s=20.0)
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name)).json()
    assert d["state"] == "failed" and "Try again" in d["error"] and not calls and not stopped
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, retry=1)).json()
    assert d["state"] == "computing" and stopped == [alive] and len(calls) == 1
    # another pair's request while a different computation hangs: that one is stopped and this one started
    mc._write_progress(j, state="running", what="1-3", pid=alive, started=old, estimate_s=20.0)
    d = cl.get("/api/project/latent/morph/contacts", params=dict(job=j.name, a=2, b=3)).json()
    assert d["state"] == "computing" and d["running"] == "2-3" and stopped == [alive, alive] and len(calls) == 2
    # a long estimate (a large model): ten times it before it reads as failed
    mc._write_progress(j, state="running", what="steps", pid=alive, started=old, estimate_s=200.0)
    assert mc.progress_of(j)["state"] == "running"
