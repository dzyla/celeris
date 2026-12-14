# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Place molecules: opacity of the placed types and segmentations (scene.json round trip, the exports: ChimeraX
transparency, glTF material alpha / BLEND), a job whose type labels hold non-ASCII text ("144_tomoclass3d_k2 · class 1")
run in a process with an ASCII locale and stdout, and a TomoPick with no candidates thresholded again. CPU only."""
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

from celeris import jobs
from celeris import placemol as pm
from celeris import tomo_pick as tp
from celeris.maputil import write_mrc

from test_tomoview import tomo_project  # noqa: F401  (the fixture)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _ball(path, n=24, apix=10.0):
    g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    write_mrc(path, np.exp(-(g ** 2).sum(0) / (2 * 3.0 ** 2)).astype(np.float32), apix)
    return path


def _glb(path):
    raw = open(path, "rb").read()
    jl = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + jl])


def test_opacity_saved_restored_and_exported(tomo_project, tmp_path):  # noqa: F811
    P, j1, j2, j3, balls = tomo_project
    mp = _ball(str(tmp_path / "ball.mrc"))
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False})
    jobs.registry()["PlaceMolecules"].run(P, j)
    j = P.job(j.id)
    sc = pm.scene_of(P, j)
    un = sc["units"][0]["name"]
    assert sc["types"][0].get("opacity", 1.0) == 1.0                   # a scene without it: opaque
    doc = _glb(os.path.join(j.path, "exports", f"{un}.glb"))
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3] == 1.0
    assert doc["materials"][0].get("alphaMode", "OPAQUE") == "OPAQUE"
    cxc = open(os.path.join(j.path, "exports", "scene.cxc"), encoding="utf-8").read()
    assert "transparency" not in cxc
    # half transparent: saved with the job, in scene.json, ChimeraX and glTF
    r = pm.save_edits(P, j, {"opacity": {"t1": 0.4}, "look": {"alpha": 0.7}})
    assert r["reexported"]
    sc = pm.scene_of(P, j)
    assert sc["types"][0]["opacity"] == pytest.approx(0.4) and sc["edits"]["opacity"] == {"t1": 0.4}
    assert sc["edits"]["look"]["alpha"] == 0.7
    doc = _glb(os.path.join(j.path, "exports", f"{un}.glb"))
    m = doc["materials"][0]
    assert m["pbrMetallicRoughness"]["baseColorFactor"][3] == pytest.approx(0.4) and m["alphaMode"] == "BLEND"
    assert len(doc["nodes"]) == sc["types"][0]["n"]
    cxc = open(os.path.join(j.path, "exports", "scene.cxc"), encoding="utf-8").read()
    assert "transparency 0.6" in cxc                                    # ChimeraX: 1 - opacity
    # fully transparent = hidden: no copies in glTF, the model hidden in ChimeraX
    pm.save_edits(P, j, {"opacity": {"t1": 0}})
    doc = _glb(os.path.join(j.path, "exports", f"{un}.glb"))
    assert not doc["nodes"]
    assert "hide #1.2 models" in open(os.path.join(j.path, "exports", "scene.cxc"), encoding="utf-8").read()
    # values out of range are clamped; back to opaque
    pm.save_edits(P, j, {"opacity": {"t1": 7}})
    assert pm.scene_of(P, j)["types"][0]["opacity"] == 1.0
    assert _glb(os.path.join(j.path, "exports", f"{un}.glb"))["materials"][0].get("alphaMode", "OPAQUE") == "OPAQUE"


def test_segmentation_opacity_and_reexport(tomo_project, tmp_path):  # noqa: F811
    """A segmentation (a label map on the tomogram's grid named after its series) half transparent: scene.json, the
    glTF (its surface kept on a re-export: the meshes come back from data/NNN/segments) and ChimeraX's transparency."""
    P, j1, j2, j3, balls = tomo_project
    mp = _ball(str(tmp_path / "ball.mrc"))
    j0 = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False})
    jobs.registry()["PlaceMolecules"].run(P, j0)
    U = pm.scene_of(P, j0)["units"][0]
    nz, ny, nx = U["shape"]
    g = np.mgrid[:nz, :ny, :nx].astype(np.float64)
    r = np.sqrt((g[0] - nz / 2) ** 2 + (g[1] - ny / 2) ** 2 + (g[2] - nx / 2) ** 2)
    lab = str(tmp_path / f"{U['name']}_labels.mrc")
    write_mrc(lab, (2 * (np.abs(r - 15) < 2)).astype(np.float32), U["apix"])
    j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": False, "segmentation": [lab]})
    jobs.registry()["PlaceMolecules"].run(P, j)
    j = P.job(j.id)
    sc = pm.scene_of(P, j)
    sg = sc["segments"][0]
    glb = os.path.join(j.path, "exports", f"{U['name']}.glb")
    n_mesh = len(_glb(glb)["meshes"])
    assert n_mesh == 2 and pm.opacity_of(sg) == 1.0
    r = pm.save_edits(P, j, {"opacity": {sg["key"]: 0.25, "t1": 0.5}, "colors": {sg["key"]: "#00ff00"}})
    assert r["reexported"]
    sc = pm.scene_of(P, j)
    assert sc["segments"][0]["opacity"] == 0.25 and sc["segments"][0]["color"] == "#00ff00"
    doc = _glb(glb)
    assert len(doc["meshes"]) == n_mesh                                 # the segmentation's surface is still there
    m = doc["materials"][1]
    assert m["alphaMode"] == "BLEND" and m["pbrMetallicRoughness"]["baseColorFactor"] == [0.0, 1.0, 0.0, 0.25]
    cxc = open(os.path.join(j.path, "exports", "scene.cxc"), encoding="utf-8").read()
    assert "transparency #1.3 75 target s" in cxc and "color #1.3 #00ff00" in cxc and "transparency 0.5" in cxc


ASCII_RUN = r'''
import locale, sys, tempfile, pathlib
assert locale.getpreferredencoding(False).lower() in ("ascii", "ansi_x3.4-1968", "us-ascii"), locale.getpreferredencoding(False)
assert sys.stdout.encoding.lower() in ("ascii", "us-ascii"), sys.stdout.encoding
sys.path.insert(0, sys.argv[2])
import numpy as np
from celeris import jobs, placemol as pm
from celeris.maputil import write_mrc
import test_tomoview as tvt
class F:
    def mktemp(self, n):
        return pathlib.Path(tempfile.mkdtemp(prefix=n, dir=sys.argv[1]))
P, j1, j2, j3, balls = tvt.tomo_project.__wrapped__(F())
n = 24
g = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
mp = sys.argv[1] + "/ball.mrc"
write_mrc(mp, np.exp(-(g ** 2).sum(0) / 18.0).astype(np.float32), 10.0)
real = pm.resolve_types
def labelled(*a, **k):                     # a classification's label ("144_tomoclass3d_k2 \u00b7 class 1")
    out = real(*a, **k)
    for t in out:
        t["label"] += " \u00b7 class 1 (\u00c5)"
    return out
pm.resolve_types = labelled
j = jobs.new_job(P, "PlaceMolecules", {"particles": [j3.id]}, {"maps": [mp], "check": True, "segmentation": []})
s = jobs.registry()["PlaceMolecules"].run(P, j)
j = P.job(j.id)
assert j.status == "finished", (j.status, P.summary_of(j))
sc = pm.scene_of(P, j)
assert "\u00b7" in sc["types"][0]["label"]
assert "\u00b7" in open(j.path + "/exports/t1.obj", encoding="utf-8").readline()
r = pm.save_edits(P, j, {"colors": {"t1": "#112233"}, "opacity": {"t1": 0.5}})
assert r["reexported"]
print("ascii run ok \u00b7")
'''


@pytest.mark.skipif(os.name == "nt", reason="Windows has no ASCII locale")
def test_job_in_an_ascii_locale(tmp_path):
    """A PlaceMolecules job failed with UnicodeEncodeError ('\\xb7' of "· class 1") in a process whose
    locale was ASCII: every file the job writes names its encoding, and a log line printed to an ASCII stdout is
    escaped instead of failing the job."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "LANG", "PYTHONUTF8", "PYTHONIOENCODING"))}
    env.update(LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", PYTHONIOENCODING="ascii",
               CELERIS_DEVICE="cpu", PYTHONPATH=os.pathsep.join([ROOT, env.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, "-c", ASCII_RUN, str(tmp_path), HERE], env=env, capture_output=True,
                       timeout=600, cwd=str(tmp_path))
    out = p.stdout.decode("ascii", "replace") + p.stderr.decode("ascii", "replace")
    assert p.returncode == 0, out[-3000:]
    assert "ascii run ok \\xb7" in out


def test_rethreshold_of_a_pick_job_without_candidates(tomo_project):  # noqa: F811
    """A TomoPick that found no candidates thresholded again: save_picks had nothing to concatenate."""
    from celeris.tomo_io import TiltSeriesSet
    P, j1, j2, j3, balls = tomo_project
    empty = P.new_job("TomoPick", dict(j3.params), [P.job(j3.inputs[0])], "nothing")
    src = TiltSeriesSet.load(P, j3)
    tp.save_picks(P, empty, src, {0: tp.picks_table(src.series[0]["name"], np.zeros((0, 3)), np.zeros(0))})
    P.set_status(empty, "finished", {"picks": 0})
    new = tp.rethreshold(P, empty, 0.5)
    assert P.job(new.id).status == "finished" and P.summary_of(new)["picks"] == 0
    assert tp.load_picks(P, new, keep_only=False) == {}
