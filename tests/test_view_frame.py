# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's framing of maps (viewframe.py, gallery payloads, /api/project/volume, /compare, /mapviews): a map of
a job with known particles is shown in a cube fixed in Å from the particle size the job used - the same for two runs at
another max_res_a (another pixel size per box), a live iteration's downsampled map, a Sharpen of it, and a noisier
map - and the header says the box and the cube shown. Helical maps whole, maps without a known size "tight"; the
viewer's frame=tight / box. CPU, a few seconds."""
import json
import math
import struct

import numpy as np

from celeris import gallery, viewframe
from celeris.maputil import write_mrc
from celeris.project import Project


def _parse(b):
    n = struct.unpack("<I", b[:4])[0]
    return json.loads(b[4:4 + n]), b[4 + n:]


def _particle(n, apix, radius_a=60.0, noise=0.02, seed=0):
    """A ball of radius_a Å (and a smaller blob) in a box of n px at apix: the same object at any pixel size."""
    rng = np.random.default_rng(seed)
    z, y, x = (np.indices((n, n, n)) - n // 2).astype(np.float32) * apix
    r = np.sqrt(x * x + y * y + z * z)
    v = 1.0 / (1 + np.exp((r - radius_a) / 3.0)) + 0.6 * np.exp(-((x - 30) ** 2 + y ** 2 + (z - 30) ** 2) / 200)
    return (v + noise * rng.standard_normal(v.shape)).astype(np.float32)


def _project(tmp_path):
    prj = Project(str(tmp_path / "p"))
    ex = prj.new_job("Extract", dict(particle_a=160.0, box_a_used=300.0), [], "x")
    prj.set_status(ex, "finished", {})
    jobs = {}
    for name, res in (("fine", 3.0), ("coarse", 8.0)):
        j = prj.new_job("Refine3D", dict(particles=ex.id, max_res_a=res, diameter_a=0.0, mask="auto"), [ex.id], name)
        n = 150 if name == "fine" else 64                    # the same 300 Å box at 2.0 / 4.69 Å/px
        prj.write_mrc(j.out("map.mrc"), _particle(n, 300.0 / n, noise=0.02 if name == "fine" else 0.15, seed=n), 300.0 / n)
        prj.set_status(j, "finished", {})
        jobs[name] = j
    return prj, ex, jobs


def test_payload_frame_is_fixed_in_angstrom(tmp_path):
    a = write_mrc(str(tmp_path / "a.mrc"), _particle(150, 2.0, noise=0.02, seed=1), 2.0)
    b = write_mrc(str(tmp_path / "b.mrc"), _particle(64, 300 / 64, noise=0.25, seed=2), 300 / 64)
    info = dict(rule="particle", diameter_a=200.0, source="test")
    ha, _ = _parse(gallery.volume_payload(a, 96, frame_a=220.0, frame_info=info))
    hb, _ = _parse(gallery.volume_payload(b, 96, frame_a=220.0, frame_info=info))
    for h in (ha, hb):
        assert h["frame"]["rule"] == "particle" and abs(h["frame"]["box_a"] - 300) < 0.6
        assert abs(h["frame"]["shown_a"] - 220) <= 300 / 64 + 0.1            # within one voxel of the coarse map
        assert abs(h["extent"] - 200 / h["frame"]["shown_a"]) < 1e-3         # the first zoom: the particle size
    # "tight" (each map's own density) differs between the clean and the noisy map; whole box = the box
    ta, _ = _parse(gallery.volume_payload(a, 96))
    assert ta["frame"]["rule"] == "tight" and ta["frame"]["shown_a"] < 300
    hb2, _ = _parse(gallery.volume_payload(b, 96, frame_a=math.inf, frame_info=dict(rule="box")))
    assert hb2["crop"] == 64 and abs(hb2["frame"]["shown_a"] - 300) < 0.1
    # comparison payloads and the job page's projections take the same frame
    hc, _ = _parse(gallery.compare_payload([a, a], 64, frame_a=220.0, frame_info=info))
    assert abs(hc["frame"]["shown_a"] - 220) <= 2.1
    assert abs(gallery.map_views(a, 64, frame_a=220.0)["shown_a"] - 220) <= 2.1
    assert abs(gallery.map_views(b, 64, frame_a=220.0)["shown_a"] - 220) <= 300 / 64 + 0.1


def test_frame_of_jobs(tmp_path):
    prj, ex, jobs = _project(tmp_path)
    fa = viewframe.frame_of(prj, jobs["fine"].find("map.mrc"))
    fb = viewframe.frame_of(prj, jobs["coarse"].find("map.mrc"))
    assert fa == fb and fa["diameter_a"] == 200.0 and fa["side_a"] == 220.0       # 1.25 x 160 Å, x 1.1
    # a live map in the job's folder, a Sharpen of the refinement: the same frame
    import os
    live = os.path.join(jobs["fine"].path, "live", "live3d_m1.mrc")
    os.makedirs(os.path.dirname(live))
    write_mrc(live, _particle(64, 300 / 64), 300 / 64)
    assert viewframe.frame_of(prj, live) == fa
    sh = prj.new_job("Sharpen", dict(refinement=jobs["fine"].id), [jobs["fine"].id], "s")
    prj.write_mrc(sh.out("sharpened.mrc"), _particle(150, 2.0), 2.0)
    assert viewframe.frame_of(prj, sh.find("sharpened.mrc"))["side_a"] == 220.0
    # the job's own mask diameter wins over the particle size; a user mask larger than both wins
    own = prj.new_job("Refine3D", dict(particles=ex.id, diameter_a=240.0, mask="auto"), [ex.id], "own")
    prj.write_mrc(own.out("map.mrc"), _particle(150, 2.0), 2.0)
    assert viewframe.frame_of(prj, own.find("map.mrc"))["side_a"] == 264.0
    mk = prj.new_job("MaskCreate", {}, [jobs["fine"].id], "m")
    z, y, x = (np.indices((150,) * 3) - 75).astype(np.float32) * 2.0
    prj.write_mrc(mk.out("mask.mrc"), (np.sqrt(x * x + y * y + z * z) < 130).astype(np.float32), 2.0)
    um = prj.new_job("Refine3D", dict(particles=ex.id, diameter_a=0.0, mask=str(mk.id)), [ex.id, mk.id], "um")
    prj.write_mrc(um.out("map.mrc"), _particle(150, 2.0), 2.0)
    fu = viewframe.frame_of(prj, um.find("map.mrc"))
    assert 255 < fu["diameter_a"] < 265 and "solvent mask" in fu["source"]
    # helical: the whole box; an imported map: no known size
    hel = prj.new_job("Refine3D", dict(particles=ex.id, helical_rise_a=4.75), [ex.id], "h")
    prj.write_mrc(hel.out("map.mrc"), _particle(64, 4.0), 4.0)
    assert math.isinf(viewframe.frame_of(prj, hel.find("map.mrc"))["side_a"])
    im = prj.new_job("ImportMap", {}, [], "i")
    prj.write_mrc(im.out("map.mrc"), _particle(64, 4.0), 4.0)
    assert viewframe.frame_of(prj, im.find("map.mrc")) is None
    side, info = viewframe.choose(prj, im.find("map.mrc"))
    assert side is None and info["rule"] == "tight" and info["asked"] == "particle"


def test_endpoints_frame(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, ex, jobs = _project(tmp_path)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    rel = {k: prj.rel(j.find("map.mrc")) for k, j in jobs.items()}
    heads = {k: _parse(c.get("/api/project/volume", params=dict(path=p, size=96), headers=H).content)[0]
             for k, p in rel.items()}
    for h in heads.values():
        assert h["frame"]["rule"] == "particle" and h["frame"]["diameter_a"] == 200.0
    assert abs(heads["fine"]["frame"]["shown_a"] - heads["coarse"]["frame"]["shown_a"]) <= 300 / 64 + 0.1
    t = _parse(c.get("/api/project/volume", params=dict(path=rel["fine"], size=96, frame="tight"), headers=H).content)[0]
    assert t["frame"]["rule"] == "tight"
    k = _parse(c.get("/api/project/volume", params=dict(path=rel["fine"], size=96, frame="tight", side=150),
                     headers=H).content)[0]
    assert k["frame"]["rule"] == "tight" and abs(k["frame"]["shown_a"] - 150) <= 2.1      # a view's kept tight cube
    b = _parse(c.get("/api/project/volume", params=dict(path=rel["fine"], size=96, frame="box"), headers=H).content)[0]
    assert b["frame"]["rule"] == "box" and b["crop"] == 150
    cm = _parse(c.get("/api/project/compare", params=dict(paths="\n".join(rel.values()), size=64), headers=H).content)[0]
    assert cm["frame"]["rule"] == "particle" and abs(cm["frame"]["shown_a"] - 220) <= 2.1
    views = [c.get("/api/project/mapviews", params=dict(path=p), headers=H).json() for p in rel.values()]
    assert all(v["frame"]["rule"] == "particle" for v in views)
    assert abs(views[0]["shown_a"] - views[1]["shown_a"]) <= 300 / 64 + 0.1


def test_local_resolution_colour_range_from_the_particle(tmp_path):
    """A locally filtered map keeps a faint halo outside the mask; the local-resolution map holds 10 x Nyquist outside
    its own mask and large values in the solvent inside it. The colour range comes from the particle (the solvent mask
    beside the local-resolution map, the outside value left out): the same as for the masked map."""
    n, apix = 64, 2.0
    z, y, x = np.meshgrid(*(np.arange(n) - n / 2,) * 3, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    core = np.exp(-(r / 8.0) ** 2).astype(np.float32)
    halo = (0.1 * np.exp(-(r / 22.0) ** 2)                                # low-passed density past the mask
            + 1e-5 * np.random.default_rng(0).standard_normal(r.shape)).astype(np.float32)
    mask = (r < 14).astype(np.float32)
    lr = np.where(r < 14, 3.0 + r / 14.0, np.where(r < 26, 9.0 + r / 2.0, 40.0)).astype(np.float32)
    d = str(tmp_path)
    write_mrc(f"{d}/j001_map.mrc", core * mask, apix)
    write_mrc(f"{d}/j001_localres_filtered.mrc", core + halo, apix)
    write_mrc(f"{d}/j001_localres.mrc", lr, apix)
    write_mrc(f"{d}/j001_mask.mrc", mask, apix)

    def rng(m):
        b = gallery.volume_payload(f"{d}/{m}", 64, f"{d}/j001_localres.mrc", True, False, None, frame_a=n * apix)
        k = struct.unpack("<I", b[:4])[0]
        c = json.loads(b[4:4 + k])["color"]
        return c["lo"], c["hi"]
    plain, filtered = rng("j001_map.mrc"), rng("j001_localres_filtered.mrc")
    assert plain[1] < 5 and filtered[1] < 5, (plain, filtered)
