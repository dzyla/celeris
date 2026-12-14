# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch must not hash each pick's uid from its float64 position while the picks table holds float32 and an Extract
of those picks hashes what it reads: at pixel sizes where px x apix lands on a 0.05 Å rounding edge the two uids differ
(1.35 Å/px: 38 % of random positions, 0.83: 10 %, 1.41: 9 %), and jobs._posed_particles would leave those particles
out of a Reconstruct / Refine3D at the TemplateMatch poses without a word."""
import numpy as np
import pytest

from celeris import jobs, tm2d
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris.project import Project, particle_uids


@pytest.mark.parametrize("legacy", [False, True])
def test_templatematch_poses_reach_every_extracted_particle(tmp_path, legacy):
    apix, H, W = 1.35, 480, 480
    rng = np.random.default_rng(4)
    f = tmp_path / "raw" / "mov_000.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(rng.bytes(4096))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    prj.write_mrc(path, rng.normal(size=(H, W)).astype(np.float32), apix, "float32")
    prj.add_micrograph(mc, mid, path, apix, (H, W), pp.CTFFit(12000.0, 12000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    # nine picks on the pixel grid, as the search gives them (yx px x apix in float64)
    yx = np.array([(y, x) for y in (91, 243, 389) for x in (93, 241, 387)])
    xy = yx[:, ::-1] * np.array([apix, apix])
    fp = prj.movie(mid)["fingerprint"]
    assert (particle_uids(fp, xy) != particle_uids(fp, xy.astype(np.float32))).any()   # the case this test is about
    tj = prj.new_job("TemplateMatch", dict(micrographs=mc.id, sym="C1", diameter_a=60.0, min_dist_frac=0.4), [mc], "tm")
    n = len(xy)
    r = dict(xy_a=xy, z=np.full(n, 9.0), local_std=np.ones(n), mean=np.zeros(n), cc=np.ones(n), rot=np.zeros(n),
             tilt=np.zeros(n), psi=np.zeros(n), dz=np.zeros(n), ctf=(12000.0, 12000.0, 0.0), threshold=7.0)
    tm2d.write_micrograph(prj, prj.job(tj.id), mid, r)
    if legacy:                                            # a job made before: uids of the float64 positions
        t = prj.table(tj, "particles").read()
        mv = t.pop("movie")
        t["uid"] = particle_uids(fp, xy)
        prj.table(tj, "particles").write(t, mv)
    prj.table(tj, "picks").close()
    prj.table(tj, "particles").close()
    prj.set_status(tj, "finished", dict(picks=n))
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=64))
    pl.run(prj, [ex])
    assert len(prj.particles(ex)) == n
    src, ps, *_ = jobs._posed_particles(prj, prj.job(ex.id), prj.job(ex.id), prj.job(tj.id))
    assert src.N == n
