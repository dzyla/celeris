# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Job pages of imports say what happened (importinfo.py; web/pages.js importCardHtml / stageStandIn /
stageImportedParticles): an ImportParticles job and the Import / MotionCtf / Extract jobs it makes, an ImportMicrographs
and an ImportMap. The job payload (/api/project/job) carries `imported` - who made the job from what, what its rows hold,
whether the micrographs it names are on this machine - and, in a real browser (headless Chromium; skipped without
playwright), each page draws it and none is empty. CPU, ~30 s.

    - a cryoSPARC .cs with 3D poses, half sets and a repeated row, micrographs not on disk: the stand-in Import and
      MotionCtf say no movies / nothing fitted, the Extract page shows the particles as the stacks hold them (sign
      included) and the 2 optics groups; the stand-ins cannot be scanned or continued;
    - a RELION star (2 optics groups) whose micrographs are on disk: the usual micrograph panel, the MotionCtf's rows from the catalog
      (defocus per micrograph from the file), the box drawn at the micrograph's pixel size;
    - a plain .mrcs stack: each stack stands in for a micrograph, no panel;
    - ImportMicrographs: its Import / MotionCtf say they were made by it, panel kept;
    - ImportMap: a line on the map page.

    pytest -q tests/test_import_pages.py
"""
import os
import socket
import subprocess
import sys
import time

import mrcfile
import numpy as np
import pytest

from celeris import jobs as jb
from celeris.project import Project
from celeris.scheduler import queue_job, run_job

quiet = dict(log=lambda *a: None)


def _import(prj, path, label, **settings):
    j = queue_job(prj, "ImportParticles", {}, dict(path=path, **settings), label)
    run_job(prj, j, **quiet)
    s = prj.summary_of(j)
    assert prj.job(j).status == "finished", s
    return [prj.job(j)] + [prj.job(s[k]) for k in ("import_job", "micrographs_job", "particles_job")]


def _build(root):
    """The project: cryoSPARC (no micrographs here), RELION (micrographs here), a plain stack, ImportMicrographs,
    ImportMap. Returns {name: [jobs]}."""
    from test_import_formats import _cs_set, _plain_stack, _relion_set
    from test_import_micrographs import _cs_project
    root = str(root)
    prj = Project(os.path.join(root, "prj"))
    out = {}
    cs, imgs, a, ctf = _cs_set(os.path.join(root, "cs"), poses=True)
    rows = np.load(cs)                                  # a repeated row: dropped, counted
    with open(cs, "wb") as f:
        np.save(f, np.concatenate([rows, rows[:1]]))
    out["cs"] = _import(prj, cs, "cs")
    rr = os.path.join(root, "relion")
    star = _relion_set(rr, groups=2)[0]
    for m in range(3):                                  # its micrographs on disk (1 A/px, as the star's optics say)
        p = os.path.join(rr, "MotionCorr", "job002", "Movies", f"mic{m:03d}.mrc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with mrcfile.new(p, overwrite=True) as f:
            f.set_data(np.random.default_rng(m).normal(size=(1024, 1024)).astype(np.float32))
            f.voxel_size = 1.0
    out["relion"] = _import(prj, star, "relion", particle_a=40)
    out["stack"] = _import(prj, _plain_stack(os.path.join(root, "plain", "stack.mrcs"), 32), "stack",
                           invert="no")         # noise only: no contrast to decide
    csdir, raw, cmics = _cs_project(_Tmp(os.path.join(root, "mics")))
    j = jb.new_job(prj, "ImportMicrographs", {}, dict(ctf="cryosparc", ctf_file=cmics[:-3] + ".csg", micrographs=raw))
    jb.registry()["ImportMicrographs"].run(prj, j, **quiet)
    j = prj.job(j.id)
    out["mics"] = [j, prj.job(j.params["import_job"]), prj.job(j.params["micrographs_job"])]
    mp = os.path.join(root, "map.mrc")
    with mrcfile.new(mp, overwrite=True) as f:
        f.set_data(np.random.default_rng(0).normal(size=(24, 24, 24)).astype(np.float32))
        f.voxel_size = 2.0
    j = jb.new_job(prj, "ImportMap", {}, dict(path=mp), "map")
    jb.registry()["ImportMap"].run(prj, j, **quiet)
    out["map"] = [prj.job(j.id)]
    return prj, out


class _Tmp(str):
    """A path that answers `/` as tmp_path does (the helpers of other test files take a tmp_path)."""
    def __truediv__(self, other):
        return _Tmp(os.path.join(self, other))


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:      # (put back after this file: the rest of the process keeps its device)
        if "CELERIS_DEVICE" not in os.environ:
            mp.setenv("CELERIS_DEVICE", "cpu")
        root = tmp_path_factory.mktemp("imports")
        prj, out = _build(root)
        yield root, prj, out


@pytest.fixture(scope="module")
def client(P):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from celeris import webapp
    root, prj, out = P
    return TestClient(webapp.create(str(root / "web"), project_dir=prj.root))


def _info(client, j):
    r = client.get("/api/project/job", params={"job": j.name})
    assert r.status_code == 200, r.text
    return r.json()["imported"]


def test_cryosparc_import_and_its_stand_ins(P, client):
    root, prj, out = P
    ip, imp, mc, ex = out["cs"]
    i = _info(client, ip)
    assert i["kind"] == "import_particles"
    assert "Imported 24 particles of 4 micrographs from J7_particles.cs" in i["lead"] and "3D poses kept with their half sets" in i["lead"]
    rows = dict(i["rows"])
    assert rows["File"].endswith("J7_particles.cs")
    assert rows["Images"].startswith("read where they are, from 4 image files")
    assert rows["Protein contrast"].startswith("dark in the file: negated as read") and "decided from the data" in rows["Protein contrast"]
    assert rows["CTF"].startswith("the file's values") and rows["3D poses"] == "kept in this job, with their half sets"
    assert rows["Repeated rows"].startswith("1 rows left out: each repeats a particle")
    assert rows["Optics groups"].startswith("2 from the file") and rows["Time"].endswith(")")
    assert [m["name"] for m in i["made"]] == [imp.name, mc.name, ex.name]

    i = _info(client, imp)
    assert i["kind"] == "standin_import" and not i["show_panel"] and i["made_by"]["name"] == ip.name
    assert "no movies were imported; these 4 rows stand for the micrographs named in the file" in i["lead"]
    assert i["on_disk"] == dict(i["on_disk"], total=4, checked=4, found=0, of="micrographs")
    assert dict(i["rows"])["Files"].startswith("not on this machine (4 of the 4 paths looked for, none found)")

    i = _info(client, mc)
    assert i["kind"] == "standin_motionctf" and not i["show_panel"]
    assert "nothing was motion-corrected or CTF-fitted here" in i["lead"]
    rows = dict(i["rows"])
    assert rows["Pixel size"] == "1 Å/px" and rows["Optics"].startswith("300 kV, Cs 2.7 mm")
    assert rows["Defocus"].startswith("median 1.") and i["ctf"]["n"] == 4 and i["ctf"]["shape"] == [500, 400]
    m = client.get("/api/project/mics", params={"job": mc.name}).json()      # rows from the catalog (no stats files)
    assert m["n"] == 4 and all(r["defocus_a"] > 10000 for r in m["rows"])
    st = client.get("/api/project/micstate", params={"job": mc.name, "stem": m["rows"][0]["stem"]})
    if st.status_code == 200:                                                  # (the panel's "not available" text)
        assert "Not on this machine" in st.json()["message"]

    i = _info(client, ex)
    assert i["kind"] == "imported_extract" and not i["show_panel"] and i["poses_job"]["name"] == ip.name
    assert "24 particles of 4 micrographs, read where they are from the file's image stacks" in i["lead"]
    rows = dict(i["rows"])
    assert rows["3D poses"].startswith("kept in Import particles") and rows["Micrographs"].startswith("not on this machine")
    g = client.get("/api/project/ptcls", params={"job": ex.name, "n": 6}).json()   # the particle card: in place, signed
    assert len(g["tiles"]) == 6 and g["box"] == 32
    v = client.get("/api/project/jobview", params={"job": ex.name}).json()
    assert v["particles"] == 24 and v["particle_a"] == round(v["particle_a"], 1)


def test_optics_groups_table(P, client):
    root, prj, out = P
    i = _info(client, out["relion"][3])
    assert [(g["group"], g["name"], g["particles"]) for g in i["optics_groups"]] == [(1, "opticsGroup1", 10), (2, "opticsGroup2", 5)]
    assert dict(i["rows"])["Optics groups"].startswith("2 from the file")


def test_relion_import_with_micrographs_here(P, client):
    root, prj, out = P
    ip, imp, mc, ex = out["relion"]
    for j in (imp, mc, ex):
        i = _info(client, j)
        assert i["show_panel"] and i["on_disk"]["found"] == 3, (j.name, i)
    assert dict(_info(client, imp)["rows"])["Files"].startswith("on this machine (3 of 3")
    m = client.get("/api/project/mics", params={"job": ex.name}).json()
    assert m["n"] == 3 and all(r["particles"] == 5 and r["defocus_a"] > 10000 for r in m["rows"])
    d = client.get("/api/project/extracted", params={"job": ex.name, "stem": m["rows"][0]["stem"]}).json()
    assert d["apix"] == pytest.approx(1.0) and d["raw_box"] == 64        # 32 px at 2 A = 64 micrograph px at 1 A


def test_plain_stack_import(P, client):
    root, prj, out = P
    ip, imp, mc, ex = out["stack"]
    for j in (imp, ex):
        i = _info(client, j)
        assert i["on_disk"]["of"] == "stacks" and not i["show_panel"]
        assert "image stacks stands in for a micrograph" in " ".join(r[1] for r in i["rows"])


def test_import_micrographs_and_map(P, client):
    root, prj, out = P
    j, imp, mc = out["mics"]
    i = _info(client, j)
    assert i["kind"] == "import_micrographs" and [m["name"] for m in i["made"]] == [imp.name, mc.name]
    assert "Imported 3 micrographs (single images, no movies)" in i["lead"] and "cryoSPARC" in i["lead"]
    i = _info(client, imp)
    assert i["show_panel"] and i["lead"].startswith(f"Made by Import micrographs {j.name[:3]}")
    i = _info(client, mc)
    assert i["show_panel"] and "single images, so no motion was corrected" in i["lead"]
    i = _info(client, out["map"][0])
    assert i["kind"] == "import_map" and "24 px at 2.0 Å/px" in i["lead"] and "no half maps" in i["lead"]
    assert client.get("/api/project/job", params={"job": out["cs"][0].name}).json()["imported"] is not None


def test_other_jobs_carry_nothing(P, client):
    root, prj, out = P
    j = prj.new_job("Class2D", {}, [], "c")
    prj.set_status(j, "finished", {})
    assert _info(client, prj.job(j.id)) is None


def test_pages_in_a_browser(P, tmp_path):
    """Each page draws what happened and something to look at (no empty page, no script error)."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    root, prj, out = P
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    logf = str(tmp_path / "dash.log")
    with open(logf, "w", encoding="utf-8") as lf:                         # (a file, not a pipe nobody reads: a full pipe stalls the server)
        p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", prj.root,
                              "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL, stdout=lf,
                             stderr=subprocess.STDOUT)
    seen = {}
    try:
        t0 = time.time()
        while "Celeris dashboard on" not in open(logf, encoding="utf-8").read():
            assert p.poll() is None and time.time() - t0 < 120, open(logf, encoding="utf-8").read()[-2000:]
            time.sleep(0.3)
        time.sleep(1.0)
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch()
                errors = []
                for w, h in ((1440, 900), (900, 1000)):
                    pg = b.new_page(viewport={"width": w, "height": h})
                    pg.on("pageerror", lambda e: errors.append(str(e)))
                    for key, js in out.items():
                        for j in js:
                            pg.goto(f"http://127.0.0.1:{port}/project#{j.name[:3]}", wait_until="domcontentloaded")
                            pg.wait_for_selector(".jpage .jhead", timeout=30000)
                            pg.wait_for_timeout(1500)
                            seen[(w, j.name)] = pg.evaluate("""() => ({
                              card: (document.querySelector('.imwhat .imlead, .ipsum') || {}).textContent || '',
                              rows: [...document.querySelectorAll('.imrows tr')].map(r => r.textContent),
                              stage: (document.querySelector('#stage') || {}).innerText || '',
                              kpis: document.querySelectorAll('#kpis .kc').length,
                              tiles: document.querySelectorAll('#ipgal figure img').length,
                              rerun: !!document.querySelector('#rerun'),
                              hscroll: document.documentElement.scrollWidth - document.documentElement.clientWidth})""")
                    pg.close()
                b.close()
        except Exception as ex:                          # noqa: BLE001 - no browser installed
            if "Executable doesn't exist" in str(ex) or "playwright install" in str(ex):
                pytest.skip("needs playwright's Chromium")
            raise
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=30)
    assert not errors, errors
    ip, imp, mc, ex = out["cs"]
    for w in (1440, 900):
        v = seen[(w, ip.name)]
        assert "Imported 24 particles" in v["card"] and any(r.startswith("Repeated rows") for r in v["rows"])
        for j in (imp, mc, ex):                          # the stand-ins: the card is the page, never an empty panel
            v = seen[(w, j.name)]
            assert v["card"].startswith(f"Made by Import particles (RELION / cryoSPARC) {ip.name[:3]}"), (j.name, v)
            assert v["kpis"] >= 3 and not v["rerun"] and v["hscroll"] <= 0, (j.name, v)
        assert seen[(w, ex.name)]["tiles"] > 0                      # the particles, read without a micrograph
        for j in out["relion"][1:] + out["mics"] + out["map"]:      # the usual page with the card above it
            assert seen[(w, j.name)]["card"], (j.name, seen[(w, j.name)])
            assert seen[(w, j.name)]["stage"].strip(), j.name
